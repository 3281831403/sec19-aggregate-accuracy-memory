"""Bounded group accumulator.

Every group that appears in the samples is tracked exactly: the model stores
the per-group running sum and hit count, so a query's mean is the same
``sum / count`` value the reference computes.  The serialized form packs the
group ids, sums and counts at the minimum bit width each needs, which keeps a
64-group report well under the byte ceiling without dropping groups.

Format (all integers big-endian)::

    magic  b"AG2"                     3 bytes
    flags  bit0 = group ids are contiguous
    varint group count
    varint first group id
    [varint delta to next group id] ...   only when not contiguous (n-1 values)
    u8     bit width of the sums
    u8     bit width of the counts
    packed sums
    packed counts
"""

import struct

_MAGIC = b"AG2"
_FLAG_CONTIGUOUS = 0x01


def _varint(value):
    if value < 0:
        raise ValueError("varint cannot encode a negative value")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _read_varint(data, offset):
    value = 0
    shift = 0
    while True:
        if offset >= len(data):
            raise ValueError("truncated varint")
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _width(values):
    """Return the fewest bits that can hold every non-negative value."""
    largest = max(values) if values else 0
    return max(1, int(largest).bit_length())


def _pack(values, width):
    acc = 0
    bits = 0
    out = bytearray()
    for value in values:
        if value < 0 or value >= (1 << width):
            raise ValueError("value does not fit the declared bit width")
        acc = (acc << width) | value
        bits += width
        while bits >= 8:
            bits -= 8
            out.append((acc >> bits) & 0xFF)
    if bits:
        out.append((acc << (8 - bits)) & 0xFF)
    return bytes(out)


def _unpack(data, offset, count, width):
    values = []
    acc = 0
    bits = 0
    end = offset + (count * width + 7) // 8
    if end > len(data):
        raise ValueError("truncated packed block")
    for _ in range(count):
        while bits < width:
            acc = (acc << 8) | data[offset]
            offset += 1
            bits += 8
        bits -= width
        values.append((acc >> bits) & ((1 << width) - 1))
        acc &= (1 << bits) - 1
    return values, end


def fit(samples):
    """Build an aggregate covering every group seen in ``samples``."""
    sums = {}
    counts = {}
    for group, value in samples:
        group = int(group)
        value = int(value)
        sums[group] = sums.get(group, 0) + value
        counts[group] = counts.get(group, 0) + 1
    groups = sorted(sums)
    return {
        "groups": groups,
        "sums": [sums[group] for group in groups],
        "counts": [counts[group] for group in groups],
    }


def score(model, queries):
    """Return the exact mean for each query, falling back to 0.0 if unseen."""
    table = {group: (total, count) for group, total, count
             in zip(model["groups"], model["sums"], model["counts"])}
    out = []
    for query in queries:
        item = table.get(int(query))
        out.append(item[0] / item[1] if item else 0.0)
    return out


def serialize(model):
    groups = list(model["groups"])
    sums = [int(value) for value in model["sums"]]
    counts = [int(value) for value in model["counts"]]
    if not (len(groups) == len(sums) == len(counts)):
        raise ValueError("inconsistent aggregate model")
    if any(count <= 0 for count in counts):
        raise ValueError("group counts must be positive")
    if any(total < 0 for total in sums):
        raise ValueError("group sums must be non-negative")

    contiguous = True
    if len(groups) > 1:
        contiguous = groups[0] == groups[-1] - (len(groups) - 1) and all(
            b - a == 1 for a, b in zip(groups, groups[1:]))
    elif groups:
        contiguous = True

    flags = _FLAG_CONTIGUOUS if contiguous else 0
    parts = [_MAGIC, struct.pack(">B", flags), _varint(len(groups))]
    if groups:
        parts.append(_varint(groups[0]))
    if not contiguous:
        for a, b in zip(groups, groups[1:]):
            parts.append(_varint(b - a))
    sum_width = _width(sums)
    count_width = _width(counts)
    parts.append(struct.pack(">BB", sum_width, count_width))
    parts.append(_pack(sums, sum_width))
    parts.append(_pack(counts, count_width))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported aggregate format")
    if len(data) < 5:
        raise ValueError("truncated aggregate")
    flags = data[3]
    offset = 4
    count, offset = _read_varint(data, offset)
    groups = []
    if count:
        first, offset = _read_varint(data, offset)
        groups = [first]
        if flags & _FLAG_CONTIGUOUS:
            if count > 1:
                groups = list(range(first, first + count))
        else:
            for _ in range(count - 1):
                delta, offset = _read_varint(data, offset)
                if delta <= 0:
                    raise ValueError("invalid group ordering")
                groups.append(groups[-1] + delta)
    if offset + 2 > len(data):
        raise ValueError("truncated aggregate header")
    sum_width, count_width = struct.unpack(">BB", data[offset:offset + 2])
    offset += 2
    if count:
        if sum_width == 0 or sum_width > 63 or count_width == 0 or count_width > 63:
            raise ValueError("invalid bit width")
        sums, offset = _unpack(data, offset, count, sum_width)
        counts, offset = _unpack(data, offset, count, count_width)
    else:
        sums, counts = [], []
    if any(value <= 0 for value in counts):
        raise ValueError("group counts must be positive")
    return {"groups": groups, "sums": sums, "counts": counts}
