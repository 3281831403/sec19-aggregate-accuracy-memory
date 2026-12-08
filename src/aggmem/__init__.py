"""Bounded group accumulator (initial implementation).

Only a fixed number of groups are tracked; samples of later groups are ignored
and queries for them fall back to zero.  Small group counts are exact.
"""

import struct

_MAGIC = b"AG1"
_CAPACITY = 8


def fit(samples):
    sums = {}
    counts = {}
    order = []
    for group, value in samples:
        group = int(group)
        value = int(value)
        if group in sums:
            sums[group] += value
            counts[group] += 1
        elif len(order) < _CAPACITY:
            sums[group] = value
            counts[group] = 1
            order.append(group)
    return {
        "groups": order,
        "sums": [sums[group] for group in order],
        "counts": [counts[group] for group in order],
    }


def score(model, queries):
    table = {group: (total, count) for group, total, count
             in zip(model["groups"], model["sums"], model["counts"])}
    out = []
    for query in queries:
        item = table.get(int(query))
        out.append(item[0] / item[1] if item else 0.0)
    return out


def serialize(model):
    parts = [_MAGIC, struct.pack(">B", len(model["groups"]))]
    for group, total, count in zip(model["groups"], model["sums"], model["counts"]):
        parts.append(struct.pack(">HdH", group, float(total), count))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported aggregate format")
    count = data[3]
    groups = []
    sums = []
    counts = []
    offset = 4
    for _ in range(count):
        group, total, hits = struct.unpack(">HdH", data[offset:offset + 12])
        offset += 12
        groups.append(group)
        sums.append(total)
        counts.append(hits)
    return {"groups": groups, "sums": sums, "counts": counts}
