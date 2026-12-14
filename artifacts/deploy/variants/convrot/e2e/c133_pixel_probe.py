"""C133: bounded offline probe of the C47/C55 preprocessed-pixel digest. No device, no weights.

Question: can ``pixels_sha256`` of ts58_c55_20261210.json (2800x1536 float32, two 448x800
keyframes, grid_thw [[1,28,50],[1,28,50]], merge 2) be reproduced from the repository's own
gradient generator? The grid matches the canvas exactly (28*16 x 50*16 = 448 x 800), so no resize
is involved; what remains unknown is the normalisation path, the patch flattening order, the patch
traversal, the channel order and the image order.

This probe enumerates those choices explicitly and prints one line per variant. It writes nothing,
uses only the standard library, and stays far below 1 GiB. A match would have established pixel
identity of the original C31 PNGs; the recorded outcome is in c133_results.md.
"""
import hashlib
import struct
import sys

W, H, PATCH, GRID_H, GRID_W = 800, 448, 16, 28, 50
TARGET = '0af45f2129f3ca017e75bfc784b9bf628bedf778878bcd179c440ad1b7a7800e'
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def f32(v):
    return struct.unpack('<f', struct.pack('<f', v))[0]


def pixels(kind):
    return [(x * 255 // (W - 1), y * 255 // (H - 1), 96) if kind == 'first'
            else (96, 255 - y * 255 // (H - 1), x * 255 // (W - 1))
            for y in range(H) for x in range(W)]


def cells(kind, patch_order):
    px = pixels(kind)
    grid = [[None] * GRID_W for _ in range(GRID_H)]
    for py in range(GRID_H):
        for pxi in range(GRID_W):
            block = []
            for dy in range(PATCH):
                base = (py * PATCH + dy) * W + pxi * PATCH
                block.extend(px[base:base + PATCH])
            grid[py][pxi] = block
    if patch_order == 'row':
        return [grid[py][pxi] for py in range(GRID_H) for pxi in range(GRID_W)]
    return [grid[py][pxi] for pxi in range(GRID_W) for py in range(GRID_H)]


NORMS = {
    'direct_half': lambda v, c: f32((v - 127.5) / 127.5),
    'rescale_then_norm': lambda v, c: f32((f32(v / 255.0) - 0.5) / 0.5),
    'double_once': lambda v, c: f32((v / 255.0 - 0.5) / 0.5),
    'rescale_only': lambda v, c: f32(v / 255.0),
    'raw255': lambda v, c: f32(float(v)),
    'imagenet': lambda v, c: f32((f32(v / 255.0) - IMNET_MEAN[c]) / IMNET_STD[c]),
}


def build(image_order, norm, layout, patch_order, bgr):
    seq = []
    for kind in image_order:
        for block in cells(kind, patch_order):
            def value(i, c):
                ch = (2 - c) if bgr else c
                return norm(block[i][ch], ch)
            if layout == 'CTHW':
                for c in range(3):
                    for _t in range(2):
                        for i in range(PATCH * PATCH):
                            seq.append(value(i, c))
            elif layout == 'TCHW':
                for _t in range(2):
                    for c in range(3):
                        for i in range(PATCH * PATCH):
                            seq.append(value(i, c))
            else:  # HWCT
                for i in range(PATCH * PATCH):
                    for c in range(3):
                        for _t in range(2):
                            seq.append(value(i, c))
    return seq


def variants():
    for name in ('direct_half', 'rescale_then_norm', 'double_once', 'rescale_only'):
        for layout in ('CTHW', 'TCHW', 'HWCT'):
            for patch_order in ('row', 'col'):
                yield ('first', 'last'), name, layout, patch_order, False
    for image_order in (('first', 'last'), ('last', 'first')):
        for name in ('raw255', 'imagenet', 'rescale_only', 'direct_half'):
            for layout in ('CTHW', 'TCHW'):
                for bgr in (False, True):
                    yield image_order, name, layout, 'row', bgr


def main():
    total = matched = 0
    for image_order, name, layout, patch_order, bgr in variants():
        values = build(image_order, NORMS[name], layout, patch_order, bgr)
        digest = hashlib.sha256(struct.pack('<%df' % len(values), *values)).hexdigest()
        total += 1
        hit = digest == TARGET
        matched += hit
        print('MATCH' if hit else '     ', '+'.join(image_order), name, layout, patch_order,
              'bgr' if bgr else 'rgb', len(values), digest, flush=True)
    print('variants', total, 'matches', matched)
    return 0 if matched == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
