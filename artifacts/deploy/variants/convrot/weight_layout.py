"""Exact on-disk layout of the deployed DiT, and the offload map built from it.

The safetensors header is metadata only: names, dtypes, shapes and byte offsets.
This module parses such a header, verifies it against the frozen pins (the same
95,416-byte JSON whose SHA-256 the baseline receipt recorded), and derives the
per-block byte composition and the resident/streamed split the 4090 recipe calls
for. No tensor payload is read, written or relayed, and no device is touched.
"""
from __future__ import annotations

import hashlib
import json
import struct
from fractions import Fraction

HEADER_JSON_BYTES = 95_416
HEADER_JSON_SHA256 = 'c1a65ff59085cbed8a6ea7c935ae7e58b1d2f870239df54c58a68fb7989e1cd8'
FILE_BYTES = 20_970_379_616
PAYLOAD_BYTES = 20_970_284_192
BLOCKS = 50
RESIDENT_BLOCKS = 10
DTYPE_COUNTS = {'BF16': 220, 'F32': 210, 'I8': 200, 'U8': 200, 'F16': 102}
DTYPE_SIZES = {'I8': 1, 'U8': 1, 'F16': 2, 'BF16': 2, 'F32': 4}
I8_FAMILIES = {'attn.qkv_proj.weight': (21504, 5376),
               'attn.out_proj.weight': (5376, 7168),
               'mlp.fc1.weight': (28672, 5376),
               'mlp.fc2.weight': (5376, 14336)}
I8_TOTAL_BYTES = 19_267_584_000
BLOCK_BYTES = 387_359_520          # every tensor of one block, all dtypes


class LayoutError(ValueError):
    """Header or verification failure, with a constant code."""


def _require(condition, code):
    if not condition:
        raise LayoutError(code)


def parse_header(raw, expected_json_sha256=HEADER_JSON_SHA256):
    """Split the length prefix from the JSON, then sanity-check the offsets."""
    _require(isinstance(raw, (bytes, bytearray)), 'raw_not_bytes')
    _require(len(raw) >= 8, 'too_short')
    length = struct.unpack('<Q', raw[:8])[0]
    _require(length == expected_json_length(len(raw)), 'header_length')
    body = bytes(raw[8:8 + length])
    digest = hashlib.sha256(body).hexdigest()
    _require(digest == expected_json_sha256, 'header_sha256')
    header = json.loads(body)
    tensors = {name: value for name, value in header.items() if name != '__metadata__'}
    _require(tensors, 'no_tensors')
    spans = []
    for name, value in tensors.items():
        dtype, shape, offsets = value['dtype'], value['shape'], value['data_offsets']
        _require(dtype in DTYPE_SIZES, 'unknown_dtype:' + str(dtype))
        expected = DTYPE_SIZES[dtype]
        for dim in shape:
            expected *= dim
        begin, end = int(offsets[0]), int(offsets[1])
        _require(end - begin == expected, 'tensor_size_mismatch:' + name)
        spans.append((begin, end, name))
    spans.sort()
    cursor = 0
    for begin, end, name in spans:
        _require(begin == cursor, 'gap_or_overlap:' + name)
        cursor = end
    _require(cursor == PAYLOAD_BYTES, 'payload_extent')
    return {'tensors': tensors, 'json_bytes': length, 'json_sha256': digest,
            'payload_bytes': cursor}


def expected_json_length(raw_length):
    return raw_length - 8 if raw_length else 0


def block_of(name):
    if not name.startswith('blocks.'):
        return None
    return int(name.split('.')[1])


def per_block_bytes(tensors):
    rows = {}
    for name, value in tensors.items():
        index = block_of(name)
        if index is None:
            continue
        bucket = rows.setdefault(index, {'I8': 0, 'BF16': 0, 'F16': 0, 'F32': 0, 'U8': 0})
        bucket[value['dtype']] += value['data_offsets'][1] - value['data_offsets'][0]
    _require(sorted(rows) == list(range(BLOCKS)), 'block_index_set')
    return rows


def verify(header):
    """Check the audited facts against this exact header; every check is explicit."""
    tensors = header['tensors']
    counts = {}
    for value in tensors.values():
        counts[value['dtype']] = counts.get(value['dtype'], 0) + 1
    _require(counts == DTYPE_COUNTS, 'dtype_counts')
    i8 = {name: value for name, value in tensors.items() if value['dtype'] == 'I8'}
    _require(len(i8) == 200, 'i8_count')
    total = sum(value['data_offsets'][1] - value['data_offsets'][0] for value in i8.values())
    _require(total == I8_TOTAL_BYTES, 'i8_total')
    for family, shape in I8_FAMILIES.items():
        members = [value for name, value in i8.items() if name.endswith('.' + family)]
        _require(len(members) == BLOCKS, 'family_copies:' + family)
        _require({tuple(value['shape']) for value in members} == {tuple(shape)},
                 'family_shape:' + family)
    scales = [name for name in tensors if name.endswith('.weight_scale')]
    _require(len(scales) == 200, 'scale_count')
    _require({tensors[name]['dtype'] for name in scales} == {'F32'}, 'scale_dtype')
    for family, shape in I8_FAMILIES.items():
        expected = (shape[0], 1)
        members = [tensors[name] for name in scales if name.endswith('.' + family + '_scale')]
        _require(len(members) == BLOCKS, 'scale_copies:' + family)
        _require({tuple(value['shape']) for value in members} == {expected},
                 'scale_shape:' + family)
    rows = per_block_bytes(tensors)
    totals = {index: sum(bucket.values()) for index, bucket in rows.items()}
    _require(set(totals.values()) == {BLOCK_BYTES}, 'block_bytes')
    dtype_totals = {dtype: sum(bucket[dtype] for bucket in rows.values()) for dtype in DTYPE_SIZES}
    _require(dtype_totals['I8'] == I8_TOTAL_BYTES, 'i8_total_from_blocks')
    global_bytes = sum(value['data_offsets'][1] - value['data_offsets'][0]
                       for name, value in tensors.items() if not name.startswith('blocks.'))
    _require(global_bytes + sum(totals.values()) == PAYLOAD_BYTES, 'payload_split')
    return {'dtype_counts': counts, 'i8_total_bytes': total, 'block_bytes': BLOCK_BYTES,
            'block_dtype_bytes': {dtype: dtype_totals[dtype] // BLOCKS for dtype in DTYPE_SIZES},
            'global_tensors': sum(1 for name in tensors if not name.startswith('blocks.')),
            'global_bytes': global_bytes}


def block_ranges(tensors, index):
    """Every byte range that belongs to one block, in disk order."""
    ranges = []
    for name, value in tensors.items():
        if block_of(name) != index:
            continue
        begin, end = (int(value['data_offsets'][0]), int(value['data_offsets'][1]))
        ranges.append({'name': name, 'dtype': value['dtype'], 'shape': list(value['shape']),
                       'begin': begin, 'end': end})
    ranges.sort(key=lambda row: row['begin'])
    return ranges


def offload_map(header, resident_blocks=RESIDENT_BLOCKS):
    """The 4090 recipe as exact byte ranges: residents kept, the rest streamed."""
    tensors = header['tensors']
    _require(0 <= resident_blocks <= BLOCKS, 'resident_out_of_range')
    streamed = list(range(resident_blocks, BLOCKS))
    streamed_bytes = sum(sum(row['end'] - row['begin'] for row in block_ranges(tensors, index))
                         for index in streamed)
    resident_block_bytes = sum(sum(row['end'] - row['begin']
                                   for row in block_ranges(tensors, index))
                               for index in range(resident_blocks))
    global_bytes = sum(value['data_offsets'][1] - value['data_offsets'][0]
                       for name, value in tensors.items() if not name.startswith('blocks.'))
    return {'resident_blocks': list(range(resident_blocks)),
            'streamed_blocks': streamed,
            'streamed_bytes_per_forward': streamed_bytes,
            'resident_block_bytes': resident_block_bytes,
            'global_bytes': global_bytes,
            'resident_footprint_bytes': resident_block_bytes + global_bytes,
            'streamed_share_of_payload': float(Fraction(streamed_bytes) / PAYLOAD_BYTES),
            'streamed_bytes_per_clip_50_forwards': streamed_bytes * 50}


def layout_receipt(raw, resident_blocks=RESIDENT_BLOCKS):
    header = parse_header(raw)
    facts = verify(header)
    mapping = offload_map(header, resident_blocks)
    tensors = header['tensors']
    witnesses = {}
    for index in (0, BLOCKS - 1):
        ranges = block_ranges(tensors, index)
        witnesses[str(index)] = {'ranges': len(ranges),
                                 'first': {key: ranges[0][key] for key in
                                           ('name', 'dtype', 'begin', 'end')},
                                 'last': {key: ranges[-1][key] for key in
                                          ('name', 'dtype', 'begin', 'end')}}
    return {
        'schema': 'h3.convrot.weight_layout/v1',
        'source': 'public safetensors header only: names, dtypes, shapes, byte offsets; '
                  'no tensor payload was read or relayed',
        'pins': {'header_json_bytes': HEADER_JSON_BYTES,
                 'header_json_sha256': HEADER_JSON_SHA256,
                 'file_bytes': FILE_BYTES, 'payload_bytes': PAYLOAD_BYTES},
        'verified': facts,
        'i8_families': {family: {'shape_nk': list(shape), 'copies': BLOCKS,
                                 'bytes': shape[0] * shape[1] * BLOCKS}
                        for family, shape in I8_FAMILIES.items()},
        'offload_map': mapping,
        'block_witnesses': witnesses,
        'reading': 'the streamed share is a byte fact, not a timing; the 4090 recipe keeps '
                   'the first ten blocks resident and streams the remaining forty',
        'not_claimable': ['header metadata is not a measurement of the running system',
                          'no bandwidth, latency, memory or parity conclusion follows from byte counts',
                          'the production worker still has to honour this layout end to end'],
    }