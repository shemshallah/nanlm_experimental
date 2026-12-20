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
