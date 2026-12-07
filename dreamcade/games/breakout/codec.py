"""AtariARI positions and Breakout brick bits, plus an independent RGB-only decoder.

Native coordinates are top-left sprite pixels. Cropped coordinates subtract 8 from
x and retain native scanlines 29,31,...,203. One native ball is 2 x 4 pixels.
"""

import numpy as np
import cv2

X0, Y0, W, H = 8, 29, 144, 88
RED = np.array([200, 72, 72], np.uint8)
BRICK_COLORS = np.array(
    [
        (200, 72, 72),
        (198, 108, 58),
        (180, 122, 48),
        (162, 162, 42),
        (72, 160, 72),
        (66, 72, 200),
    ],
    np.uint8,
)
# AtariARI identifies the brick bitmap. Column wiring below follows the 36-byte
# Breakout layout documented by OCAtari; bit shifts are little-endian.
BANK = np.array([5, 4, 4, 4, 4, 3, 3, 3, 3, 2, 2, 1, 1, 1, 1, 0, 0, 0])
BIT = np.array([6, 6, 4, 2, 0, 0, 2, 4, 6, 4, 6, 6, 4, 2, 0, 0, 2, 4])
ADDR = (5 - np.arange(6))[:, None] + 6 * BANK[None, :]
BRICK_Y = (57 - Y0) // 2
PADDLE_Y = (189 - Y0) // 2


def crop(rgb):
    return np.ascontiguousarray(rgb[Y0 : Y0 + 2 * H : 2, X0 : X0 + W])


def ram_labels(ram):
    """Vectorized, stored-space top-left coordinates. RAM still retains native sub-scanline y."""
    a = np.asarray(ram, dtype=np.int16)
    x = a[..., 99] - 49 - X0
    y = a[..., 101] + 9
    active = (a[..., 101] != 0) & (y <= 196)
    xy = np.stack([x, (y - Y0 + 1) // 2], axis=-1)
    return (
        np.where(active[..., None], xy, -1).astype(np.int16),
        a[..., 72] - 47 - X0,
        ((a[..., ADDR] >> BIT) & 1).astype(bool),
    )


def ram_decode(ram):
    xy, paddle, bricks = ram_labels(ram)
    return tuple(map(int, xy)), int(paddle), bricks


# Binned nearest-palette decoding also tolerates small diffusion RGB errors.
# 0 = black, 1 = gray boundary, 2..7 = brick/paddle/ball palette.
PALETTE = np.vstack(
    (np.zeros((1, 3), np.uint8), np.full((1, 3), 142, np.uint8), BRICK_COLORS)
)
_RGB = np.moveaxis(np.indices((32, 32, 32)), 0, -1).astype(np.int32) * 8 + 4
_LUT = (
    ((_RGB[..., None, :] - PALETTE.astype(np.int32)) ** 2)
    .sum(-1)
    .argmin(-1)
    .astype(np.uint8)
)


def objects_from_rgb(img):
    if img.shape != (H, W, 3):
        raise ValueError(img.shape)
    # Recover the board before searching for a ball. Majority coverage is robust
    # to a ball crossing an empty or partially drawn brick. No RAM argument.
    q = img >> 3
    ids = _LUT[q[:, :, 0], q[:, :, 1], q[:, :, 2]]
    tiles = ids[BRICK_Y : BRICK_Y + 18].reshape(6, 3, 18, 8)
    bricks = (tiles == np.arange(2, 8)[:, None, None, None]).sum((1, 3)) >= 12
    # Non-black, non-wall pixels; the ball can take the playfield row's color.
    # The ball is gray above the brick wall. Exclude the actual ceiling rows
    # rather than eliminating the gray palette entry everywhere.
    mask = (ids != 0).astype(np.uint8)
    mask[:2] = 0
    brickmask = np.repeat(np.repeat(bricks, 3, axis=0), 8, axis=1)
    mask[BRICK_Y : BRICK_Y + 18][brickmask] = 0
    lines = mask[PADDLE_Y : PADDLE_Y + 2].all(0)
    edges = np.flatnonzero(np.diff(np.r_[False, lines, False].astype(np.int8)))
    runs = [(int(lo), int(hi)) for lo, hi in edges.reshape(-1, 2) if hi - lo >= 5]
    for lo, hi in runs:
        mask[PADDLE_Y : PADDLE_Y + 2, lo:hi] = 0
    n, _, st, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    cand = []
    seam = BRICK_Y + 18
    for x, y, w, h, area in st[1:n]:
        if not (1 <= w <= 3 and 1 <= h <= 3 and area >= 1):
            continue
        # At the bottom brick seam ALE can draw a blue scanline directly above
        # the two red ball rows. The red body gives the RAM-coordinate origin.
        if y == seam - 1 and h == 3 and w <= 2:
            sprite = ids[y : y + h, x : x + w]
            if (sprite[0] == 7).all() and (sprite[1:] == 2).all():
                y, h = y + 1, h - 1
        cand.append((int(x), int(y), int(w), int(h)))
    return cand, [(lo, hi - lo) for lo, hi in runs], bricks


def rgb_decode(img):
    balls, paddles, bricks = objects_from_rgb(img)
    x, width = paddles[0] if len(paddles) == 1 else (-1, 0)
    return (balls[0] if len(balls) == 1 else None), x, width, bricks, len(balls)
