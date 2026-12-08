"""Public acceptance tests for sec19-aggregate-accuracy-memory.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import aggmem as mod

QUALITY_MIN = 0.9
SIZE_MAX = 800

def make_workload(seed, groups=40, records=640, queries=64, profile="base"):
    rnd = random.Random(seed)
    lo, hi = 0, 999
    if profile == "narrow":
        hi = 9
    elif profile == "high":
        lo, hi = 900, 999
    samples = [(rnd.randrange(groups), rnd.randint(lo, hi)) for _ in range(records)]
    for group in range(groups):
        samples.append((group, rnd.randint(lo, hi)))
    qs = [rnd.randrange(groups) for _ in range(queries)]
    sums = {}
    counts = {}
    for group, value in samples:
        sums[group] = sums.get(group, 0) + value
        counts[group] = counts.get(group, 0) + 1
    truth = [sums[group] / counts[group] for group in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if abs(pred - want) <= 1e-6)
    return hits / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, float) and 0.0 <= value <= 1000.0, "invalid mean value"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_group_means():
    assert_balanced(1901, groups=40, records=640)


def test_many_groups_many_records():
    assert_balanced(1902, groups=64, records=900)


def test_limited_group_count():
    assert_balanced(1903, groups=24, records=420)


def test_narrow_value_roundtrip():
    workload = make_workload(1904, groups=48, records=720, profile='narrow')
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_high_value_range():
    assert_balanced(1905, groups=56, records=800, profile='high')

