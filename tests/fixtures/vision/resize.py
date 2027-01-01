"""Writes resize.bin: pictures resized by Pillow's bicubic filter, for tests/resize.rs.

python3 tests/fixtures/vision/resize.py

Pillow 11 resized rows first, then columns; Pillow 12 does columns first when
the height shrinks much more than the width, which moves a few pixels by a
level or two. ferrostat keeps Pillow 11's order, so the passes are made one
at a time here, which gives the same bytes in every version.
"""
from pathlib import Path
from PIL import Image


def bicubic(img, size):
    """Pillow 11's resize: across the rows, then down the columns."""
    if size[0] != img.width:
        img = img.resize((size[0], img.height), Image.BICUBIC)
    if size[1] != img.height:
        img = img.resize(size, Image.BICUBIC)
    return img

# (width, height, new width, new height): a stretch of the whole picture.
RESIZE = [(64, 48, 16, 12), (100, 333, 48, 48), (501, 77, 128, 128), (20, 11, 40, 30), (9, 200, 3, 50), (1200, 900, 128, 96)]
# (width, height, side): the middle square.
SQUARE = [(64, 48, 16), (100, 333, 48), (501, 77, 48), (20, 11, 48), (33, 32, 32), (1200, 900, 48), (48, 48, 48)]


def pattern(w, h):
    b = bytearray()
    for y in range(h):
        for x in range(w):
            for c in range(3):
                b.append((x * 7 + y * 13 + c * 50 + (x * y) % 31 * 5 + ((x // 5 + y // 3) % 2) * 90) % 256)
    return Image.frombytes("RGB", (w, h), bytes(b))


out = bytearray()
for w, h, nw, nh in RESIZE:
    out += bicubic(pattern(w, h), (nw, nh)).tobytes()
for w, h, s in SQUARE:
    # As torchvision's Resize(s) then CenterCrop(s).
    short, long = (w, h) if w < h else (h, w)
    n = max(int(s * long / short), s)
    size = (s, n) if w < h else (n, s)
    img = bicubic(pattern(w, h), size)
    left, top = (size[0] - s) // 2, (size[1] - s) // 2
    out += img.crop((left, top, left + s, top + s)).tobytes()
Path(__file__).with_name("resize.bin").write_bytes(out)
