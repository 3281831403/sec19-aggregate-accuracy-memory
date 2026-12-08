"""Deterministic benchmark for sec19-aggregate-accuracy-memory.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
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


SCENES = {
    "small": {'groups': 6, 'records': 80},
    "large": {'groups': 64, 'records': 1200},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
