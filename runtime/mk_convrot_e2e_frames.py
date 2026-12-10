#!/usr/bin/env python3
"""Create the two deterministic 800x448 keyframes used for the E2E FL2VA smoke."""
import sys
from pathlib import Path

WIDTH, HEIGHT = 800, 448


def main(out_dir: Path) -> int:
    from PIL import Image
    out_dir.mkdir(mode=0o700, exist_ok=True)
    first = Image.new('RGB', (WIDTH, HEIGHT))
    last = Image.new('RGB', (WIDTH, HEIGHT))
    fp = first.load()
    lp = last.load()
    for y in range(HEIGHT):
        for x in range(WIDTH):
            fp[x, y] = (x * 255 // (WIDTH - 1), y * 255 // (HEIGHT - 1), 96)
            lp[x, y] = (96, 255 - y * 255 // (HEIGHT - 1), x * 255 // (WIDTH - 1))
    first.save(out_dir / 'first.png', format='PNG')
    last.save(out_dir / 'last.png', format='PNG')
    print('wrote', out_dir / 'first.png', out_dir / 'last.png')
    return 0


if __name__ == '__main__':
    sys.exit(main(Path(sys.argv[1])))
