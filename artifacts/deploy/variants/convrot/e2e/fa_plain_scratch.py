"""One-dimensional backing for explicitly packed FA GM packets.

The shapes of the views describe *software* NZ matrices. They must not select
an NPU storage format. All five raw launch arguments own separate rank-one ND
allocations and are only viewed; an implicit format cast, extra extent, detached
view, offset or alias is a refusal. This validates allocation/alias metadata,
not bytes or math; the diagnostic caller separately verifies physical bytes.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

NAMES = ('q', 'k', 'v', 'o', 'l')
ND_FORMAT = 2
MAX_PACKET_BYTES = 192 << 20  # also covers a single 56 x 12992 x 128 Half packet


def need(ok, message):
    if not ok:
        raise ValueError(message)


def packet_shapes(g):
    h, n, d = g.heads, g.rows, g.dim
    need(all(type(x) is int and x > 0 for x in (h, n, d)) and n % 16 == d % 16 == 0
         and d in (64, 128), 'invalid FA packet geometry')
    need(max(h * n * d * 2, h * n * 4) <= MAX_PACKET_BYTES, 'FA packet exceeds audited allocation bound')
    return {**dict.fromkeys(NAMES[:4], (1, h, d // 16, n // 16, 16, 16)), 'l': (1, h, n)}


def _dense_stride(shape):
    return tuple(math.prod(shape[i+1:]) for i in range(len(shape)))


@dataclass
class PlainScratch:
    """Own the physical flats until their exact aliases are no longer in flight."""
    bases: dict
    views: dict
    shapes: dict

    @classmethod
    def allocate(cls, t, npu, g):
        dev = t.device('npu:0')
        shapes = packet_shapes(g)
        bases, views = {}, {}
        for name, shape in shapes.items():
            dtype = t.float32 if name == 'l' else t.float16
            flat = t.empty((math.prod(shape),), dtype=dtype, device=dev)
            need(npu.get_npu_format(flat) == ND_FORMAT, 'flat GM allocation is not ND: ' + name)
            bases[name], views[name] = flat, flat.view(shape)
        result = cls(bases, views, shapes)
        result.prove(t, npu)
        return result

    def prove(self, t, npu):
        dev = t.device('npu:0')
        need(tuple(self.bases) == tuple(self.views) == tuple(self.shapes) == NAMES, 'incomplete five-GM packet')
        intervals, report = [], {}
        for name, shape in self.shapes.items():
            base, view = self.bases[name], self.views[name]
            words = math.prod(shape)
            dtype, unit = (t.float32, 4) if name == 'l' else (t.float16, 2)
            size = words * unit
            need(0 < size <= MAX_PACKET_BYTES, 'invalid GM extent: ' + name)
            need(tuple(base.shape) == (words,) and tuple(view.shape) == shape
                 and tuple(base.stride()) == (1,) and tuple(view.stride()) == _dense_stride(shape),
                 'flat/view shape or stride changed: ' + name)
            addr = base.data_ptr()
            need(type(addr) is int and addr > 0 and addr % 32 == 0, 'unaligned GM allocation: ' + name)
            for x in (base, view):
                storage = x.untyped_storage()
                need(x.device == dev and x.dtype == dtype and x.element_size() == unit
                     and x.layout == t.strided and x.is_contiguous() and x.storage_offset() == 0
                     and not x.requires_grad and npu.get_npu_format(x) == ND_FORMAT
                     and storage.nbytes() == size and x.data_ptr() == storage.data_ptr() == addr,
                     'GM storage format, extent or pointer changed: ' + name)
            end = addr + size
            need(all(end <= lo or hi <= addr for lo, hi in intervals), 'overlapping GM packets: ' + name)
            intervals.append((addr, end))
            report[name] = dict(shape=list(shape), stride=list(view.stride()), dtype=str(dtype), bytes=size,
                                format=ND_FORMAT, storage_offset=0, storage_bytes=size, pointer_alignment=32,
                                flat_shape=[words], flat_stride=[1], exact_flat_alias=True)
        return report
