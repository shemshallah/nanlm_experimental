import time
import numpy as np
import pytest
from nan_mx_scheduler import SegmentWorkScheduler


class FakeEngine:
    def wiki_bit_logits_single(self, segment):
        time.sleep(0.002)
        return np.asarray(segment, dtype=np.float32) * 2


def test_run_many_preserves_input_order():
    with SegmentWorkScheduler(FakeEngine(), workers=3) as scheduler:
        outputs = scheduler.run_many([[3], [1], [4], [2]])
    assert [int(x[0]) for x in outputs] == [6, 2, 8, 4]


def test_run_many_accepts_streaming_iterables():
    with SegmentWorkScheduler(FakeEngine(), workers=2) as scheduler:
        outputs = scheduler.run_many((x for x in [[5], [2], [7]]))
    assert [int(x[0]) for x in outputs] == [10, 4, 14]


def test_empty_input_and_closed_scheduler():
    scheduler = SegmentWorkScheduler(FakeEngine(), workers=2)
    assert scheduler.run_many([]) == []
    scheduler.close()
    with pytest.raises(RuntimeError):
        scheduler.run_many([[1]])


def test_choose_workers_maximizes_throughput_and_breaks_ties_safely():
    # Timings are batch seconds for w segments: 1/1.0=1, 2/1.1=1.818,
    # 4/3.0=1.333, so 2 workers has the highest aggregate segments/sec.
    assert SegmentWorkScheduler.choose_workers({
        1: [1.0, 1.0], 2: [1.1, 1.1], 4: [3.0, 3.0]
    }) == 2
    assert SegmentWorkScheduler.choose_workers({1: [1.0], 2: [2.0]}) == 1


def test_calibration_requires_exact_serial_equivalence():
    class BadEngine:
        def __init__(self):
            self.calls = 0
        def wiki_bit_logits_single(self, segment):
            self.calls += 1
            value = np.asarray(segment, dtype=np.float32)
            return value if self.calls <= 2 else value + 1

    with pytest.raises(RuntimeError, match="non-exact"):
        SegmentWorkScheduler.calibrate(
            BadEngine(), [[1], [2]], candidates=(1, 2), repeats=1
        )


def test_rejects_invalid_worker_count():
    with pytest.raises(ValueError):
        SegmentWorkScheduler(FakeEngine(), workers=0)


def _expected_stats(entries, hits, misses, dedup_joins=0):
    return {
        "enabled": True, "entries": entries, "hits": hits, "misses": misses,
        "dedup_joins": dedup_joins, "max_entries_per_token": 256,
        "scope": "process_wide_by_token",
    }


def test_exact_segment_cache_hits_misses_and_token_invalidation():
    engine = FakeEngine()
    token1 = f"model-v1-{id(engine)}"
    token2 = f"model-v2-{id(engine)}"
    segments = [np.array([3], dtype=np.uint8), np.array([1], dtype=np.uint8)]
    with SegmentWorkScheduler(engine, workers=2, cache_enabled=True,
                              cache_token=token1) as scheduler:
        first = scheduler.run_many(segments)
        assert scheduler.cache_stats() == _expected_stats(2, 0, 2)
        second = scheduler.run_many(segments)
        assert [int(x[0]) for x in first] == [6, 2]
        assert all(np.array_equal(a, b) for a, b in zip(first, second))
        assert scheduler.cache_stats() == _expected_stats(2, 2, 2)
        changed = scheduler.run_many([np.array([9], dtype=np.uint8)])
        assert int(changed[0][0]) == 18
        assert scheduler.cache_stats() == _expected_stats(3, 2, 3)
    with SegmentWorkScheduler(engine, workers=1, cache_enabled=True,
                              cache_token=token2) as scheduler:
        out = scheduler.run_many(segments)
        assert [int(x[0]) for x in out] == [6, 2]
        assert scheduler.cache_stats() == _expected_stats(2, 0, 2)


def test_cache_shared_across_scheduler_instances_and_inflight_dedup():
    engine = FakeEngine()
    token = f"shared-{id(engine)}"
    seg = [np.array([5], dtype=np.uint8)]
    with SegmentWorkScheduler(engine, workers=1, cache_enabled=True,
                              cache_token=token) as a:
        first = a.run_many(seg)
        assert a.cache_stats() == _expected_stats(1, 0, 1)
    with SegmentWorkScheduler(engine, workers=1, cache_enabled=True,
                              cache_token=token) as b:
        second = b.run_many(seg)
        assert np.array_equal(first[0], second[0])
        assert b.cache_stats() == _expected_stats(1, 1, 0)

    class SlowEngine:
        def wiki_bit_logits_single(self, segment):
            time.sleep(0.02)
            return np.asarray(segment, dtype=np.float32) * 3

    slow = SlowEngine()
    dup_token = f"dedup-{id(slow)}"
    dup = [np.array([4], dtype=np.uint8), np.array([4], dtype=np.uint8),
           np.array([2], dtype=np.uint8)]
    with SegmentWorkScheduler(slow, workers=2, cache_enabled=True,
                              cache_token=dup_token) as scheduler:
        outs = scheduler.run_many(dup)
        assert [int(x[0]) for x in outs] == [12, 12, 6]
        assert scheduler.cache_stats() == _expected_stats(2, 0, 2, 1)


def test_cache_requires_explicit_token_and_bytes_like_segments():
    with pytest.raises(ValueError, match="cache_token"):
        SegmentWorkScheduler(FakeEngine(), cache_enabled=True)
    with SegmentWorkScheduler(FakeEngine(), workers=1, cache_enabled=True,
                              cache_token="v1") as scheduler:
        with pytest.raises(TypeError, match="bytes-like"):
            scheduler.run_many([[1]])


def test_cache_only_pass_does_not_create_worker_pool():
    engine = FakeEngine()
    token = f"lazy-{id(engine)}"
    seg = [np.array([7], dtype=np.uint8)]
    with SegmentWorkScheduler(engine, workers=2, cache_enabled=True,
                              cache_token=token) as producer:
        first = producer.run_many(seg)
        assert producer._pool is not None
    with SegmentWorkScheduler(engine, workers=2, cache_enabled=True,
                              cache_token=token) as cached:
        second = cached.run_many(seg)
        assert cached._pool is None
        assert cached.cache_stats() == _expected_stats(1, 1, 0)
        assert np.array_equal(first[0], second[0])
    closed = SegmentWorkScheduler(engine, workers=2, cache_enabled=False)
    closed.close()
    assert closed._pool is None
