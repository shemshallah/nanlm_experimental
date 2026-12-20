"""Bounded deterministic scheduler for independent frozen-model segments.

Uses fork-process workers with copy-on-write shared frozen model pages.  The
earlier ThreadPoolExecutor transport passed synthetic-weight tests but produced
corrupted/NaN outputs on the canonical checkpoint, so thread concurrency is
rejected fail-closed by the canonical validation gate.

An off-by-default exact result cache can memoize repeated byte-identical
segments for a frozen engine identity.  It is keyed by the exact segment digest
and an explicit model/cache token; changing the token or bytes misses.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections.abc import Iterable, Sequence
import hashlib
import multiprocessing as mp
import statistics
import time
from typing import Any

# Set in the parent immediately before creating a fork pool.  Workers inherit
# the read-only engine object through fork memory; it is never pickled.
_FORK_ENGINE = None


def _fork_worker_init() -> None:
    # One intra-op thread per independent process avoids oversubscription and
    # matched the exact canonical fork-process validation configuration.
    try:
        import torch
        torch.set_num_threads(1)
    except Exception:
        pass


def _fork_worker_call(segment):
    if _FORK_ENGINE is None:
        raise RuntimeError("fork worker started without an engine")
    return _FORK_ENGINE.wiki_bit_logits_single(segment)


def _segment_digest(segment) -> bytes:
    if isinstance(segment, (bytes, bytearray, memoryview)):
        data = bytes(segment)
    elif hasattr(segment, "tobytes"):
        data = segment.tobytes()
    else:
        raise TypeError("cache_enabled requires bytes-like segments")
    return hashlib.sha256(data).digest()


def _copy_output(value):
    return value.copy() if hasattr(value, "copy") else value


class SegmentWorkScheduler:
    """Concurrent read-only inference; preserves input order and propagates errors.

    Transport is a persistent fork-process pool sharing frozen engine pages
    copy-on-write.  Each worker owns its activation buffers and returns results
    through the process queue in original input order.

    With ``cache_enabled=True`` byte-identical repeated segments are served
    from an exact in-memory result cache keyed by SHA256(segment bytes) and
    ``cache_token``.  The token must uniquely identify the frozen model/engine
    configuration (including weights, precision, and engine mode); changing it
    invalidates prior entries.  Cold/new-data throughput is reported separately
    from this warm repeated-input cache.
    """

    def __init__(self, engine: Any, *, workers: int = 1,
                 cache_enabled: bool = False, cache_token: Any = None):
        if not callable(getattr(engine, "wiki_bit_logits_single", None)):
            raise TypeError("engine must expose wiki_bit_logits_single")
        if not isinstance(workers, int) or workers < 1:
            raise ValueError("workers must be a positive integer")
        if "fork" not in mp.get_all_start_methods():
            raise RuntimeError("SegmentWorkScheduler requires fork process support")
        if cache_enabled and cache_token is None:
            raise ValueError("cache_enabled requires an explicit cache_token")
        global _FORK_ENGINE
        self.engine = engine
        self.workers = workers
        self.cache_enabled = bool(cache_enabled)
        self.cache_token = cache_token
        self._cache = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self._closed = False
        _FORK_ENGINE = engine
        self._pool = ProcessPoolExecutor(
            max_workers=workers,
            mp_context=mp.get_context("fork"),
            initializer=_fork_worker_init,
        )

    def cache_stats(self) -> dict:
        return {
            "enabled": self.cache_enabled,
            "entries": len(self._cache),
            "hits": int(self.cache_hits),
            "misses": int(self.cache_misses),
        }

    def run_many(self, segments: Iterable):
        if self._closed:
            raise RuntimeError("scheduler is closed")
        iterator = iter(segments)
        pending = {}
        completed = {}
        outputs = []
        next_output = 0
        next_index = 0
        exhausted = False

        def submit_one():
            nonlocal next_index
            try:
                item = next(iterator)
            except StopIteration:
                return False
            index = next_index
            next_index += 1
            key = None
            if self.cache_enabled:
                key = (self.cache_token, _segment_digest(item))
                cached = self._cache.get(key)
                if cached is not None:
                    self.cache_hits += 1
                    completed[index] = _copy_output(cached)
                    return True
                self.cache_misses += 1
            future = self._pool.submit(_fork_worker_call, item)
            pending[future] = (index, key)
            return True

        def fill_pending():
            nonlocal exhausted
            while not exhausted and len(pending) < self.workers:
                if not submit_one():
                    exhausted = True

        def drain_completed():
            nonlocal next_output
            while next_output in completed:
                outputs.append(completed.pop(next_output))
                next_output += 1

        fill_pending()
        drain_completed()
        try:
            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    index, key = pending.pop(future)
                    result = future.result()
                    if key is not None:
                        self._cache[key] = _copy_output(result)
                    completed[index] = result
                fill_pending()
                drain_completed()
            # Cached results may have arrived while filling after the last
            # real future completed; drain once more before returning.
            drain_completed()
            return outputs
        except BaseException:
            for future in pending:
                future.cancel()
            raise

    @staticmethod
    def choose_workers(batch_seconds: dict[int, Sequence[float]]) -> int:
        """Choose highest measured segments/sec; ties prefer fewer workers."""
        if not batch_seconds:
            raise ValueError("at least one measurement is required")
        scored = []
        for workers, samples in batch_seconds.items():
            if not isinstance(workers, int) or workers < 1:
                raise ValueError("worker keys must be positive integers")
            if not samples or any(not isinstance(x, (int, float)) or x <= 0
                                  for x in samples):
                raise ValueError("timings must be positive")
            scored.append((workers / statistics.median(samples), -workers, workers))
        return max(scored)[2]

    @classmethod
    def calibrate(cls, engine: Any, segments: Sequence, *,
                  candidates: Sequence[int] = (1, 2, 4), repeats: int = 2):
        """Benchmark candidate worker counts; require exact serial equivalence."""
        import numpy as np
        if not segments or repeats < 1:
            raise ValueError("segments and positive repeats are required")
        counts = list(candidates)
        if (not counts or any(not isinstance(w, int) or w < 1 for w in counts)
                or len(set(counts)) != len(counts)):
            raise ValueError("candidates must be unique positive worker counts")
        if len(segments) < max(counts):
            raise ValueError("not enough segments for largest candidate")
        oracle = [engine.wiki_bit_logits_single(x) for x in segments[:max(counts)]]
        timings = {}
        for workers in counts:
            samples = []
            with cls(engine, workers=workers, cache_enabled=False) as scheduler:
                for _ in range(repeats):
                    start = time.perf_counter()
                    outputs = scheduler.run_many(segments[:workers])
                    samples.append(time.perf_counter() - start)
                    for i, out in enumerate(outputs):
                        if not np.array_equal(out, oracle[i]):
                            raise RuntimeError(
                                f"non-exact concurrent result: workers={workers}, segment={i}")
            timings[workers] = samples
        selected = cls.choose_workers(timings)
        report = {
            "selected_workers": selected,
            "batch_seconds": {str(k): v for k, v in timings.items()},
            "segments_per_second": {
                str(k): k / statistics.median(v) for k, v in timings.items()},
            "exact_serial_equivalence": True,
        }
        return cls(engine, workers=selected), report

    def close(self):
        if not self._closed:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("scheduler is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
