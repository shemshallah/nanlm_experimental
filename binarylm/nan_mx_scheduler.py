"""Bounded deterministic scheduler for independent frozen-model segments.

Uses fork-process workers with copy-on-write shared frozen model pages.  The
earlier ThreadPoolExecutor transport passed synthetic-weight tests but produced
corrupted/NaN outputs on the canonical checkpoint, so thread concurrency is
rejected fail-closed by the canonical validation gate.

An off-by-default exact result cache can memoize repeated byte-identical
segments for a frozen engine identity.  Entries are keyed by the exact segment
digest and an explicit model/cache token; changing the token or bytes misses.
The cache is bounded LRU, shared across scheduler instances in the same
process for the same token, and coalesces duplicate requests already in flight.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from collections.abc import Iterable, Sequence
import hashlib
import multiprocessing as mp
import statistics
import threading
import time
from typing import Any

# Set in the parent immediately before creating a fork pool.  Workers inherit
# the read-only engine object through fork memory; it is never pickled.
_FORK_ENGINE = None

# Per-token exact segment result cache shared by scheduler instances in this
# process.  Values are copied on insertion and retrieval so callers cannot
# corrupt cached arrays.  Explicit cache_token changes invalidate by key.
_GLOBAL_CACHE: "OrderedDict[Any, OrderedDict]" = OrderedDict()
_GLOBAL_CACHE_LOCK = threading.Lock()
_CACHE_MAX_ENTRIES_PER_TOKEN = 256
_MISSING = object()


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


def _token_entries(token) -> OrderedDict:
    with _GLOBAL_CACHE_LOCK:
        try:
            entries = _GLOBAL_CACHE[token]
        except KeyError:
            entries = OrderedDict()
            _GLOBAL_CACHE[token] = entries
            while len(_GLOBAL_CACHE) > 32:
                _GLOBAL_CACHE.popitem(last=False)
        return entries


class SegmentWorkScheduler:
    """Concurrent read-only inference; preserves input order and propagates errors.

    Transport is a persistent fork-process pool sharing frozen engine pages
    copy-on-write.  Each worker owns its activation buffers and returns results
    through the process queue in original input order.

    With ``cache_enabled=True`` byte-identical repeated segments are served
    from a bounded process-wide LRU cache keyed by ``(cache_token,
    SHA256(segment_bytes))``.  The token must uniquely identify the frozen
    model/engine configuration (weights, mode, precision); changing it
    invalidates prior entries.  Duplicate requests in the same batch that are
    already in flight attach to the single computation.  Cold/new-data
    throughput is reported separately from this warm repeated-input cache.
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
        if cache_enabled:
            try:
                hash(cache_token)
            except TypeError as exc:
                raise TypeError("cache_token must be hashable") from exc
        self.engine = engine
        self.workers = workers
        self.cache_enabled = bool(cache_enabled)
        self.cache_token = cache_token
        self._cache = _token_entries(cache_token) if cache_enabled else None
        self.cache_hits = 0
        self.cache_misses = 0
        self.cache_dedup_joins = 0
        self._closed = False
        # Worker processes are forked lazily on the first cache miss.  A
        # cache-only pass therefore needs no process pool at all.
        self._pool = None

    def _submit(self, segment):
        """Fork workers on demand while keeping the inherited engine current."""
        global _FORK_ENGINE
        _FORK_ENGINE = self.engine
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers,
                mp_context=mp.get_context("fork"),
                initializer=_fork_worker_init,
            )
        return self._pool.submit(_fork_worker_call, segment)

    def cache_stats(self) -> dict:
        entries = len(self._cache) if self._cache is not None else 0
        return {
            "enabled": self.cache_enabled,
            "entries": int(entries),
            "hits": int(self.cache_hits),
            "misses": int(self.cache_misses),
            "dedup_joins": int(self.cache_dedup_joins),
            "max_entries_per_token": _CACHE_MAX_ENTRIES_PER_TOKEN,
            "scope": "process_wide_by_token",
        }

    def _cache_get(self, key):
        with _GLOBAL_CACHE_LOCK:
            value = self._cache.get(key, _MISSING)
            if value is not _MISSING:
                self._cache.move_to_end(key)
            return value

    def _cache_put(self, key, value) -> None:
        with _GLOBAL_CACHE_LOCK:
            self._cache[key] = _copy_output(value)
            self._cache.move_to_end(key)
            while len(self._cache) > _CACHE_MAX_ENTRIES_PER_TOKEN:
                self._cache.popitem(last=False)

    def run_many(self, segments: Iterable):
        if self._closed:
            raise RuntimeError("scheduler is closed")
        iterator = iter(segments)
        pending = {}
        completed = {}
        inflight = {}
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
                key = _segment_digest(item)
                cached = self._cache_get(key)
                if cached is not _MISSING:
                    self.cache_hits += 1
                    completed[index] = _copy_output(cached)
                    return True
                if key in inflight:
                    inflight[key].append(index)
                    self.cache_dedup_joins += 1
                    return True
                inflight[key] = [index]
                self.cache_misses += 1
            future = self._submit(item)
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
                        self._cache_put(key, result)
                        for waiter in inflight.pop(key):
                            completed[waiter] = (
                                result if waiter == index else _copy_output(result)
                            )
                    else:
                        completed[index] = result
                fill_pending()
                drain_completed()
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
            if self._pool is not None:
                self._pool.shutdown(wait=True, cancel_futures=True)
            self._closed = True

    def __enter__(self):
        if self._closed:
            raise RuntimeError("scheduler is closed")
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False
