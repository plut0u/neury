"""Single-frame interventions. Hooks return edited activation tensors without changing weights."""

from contextlib import contextmanager
import hashlib
import math
import numpy as np
import torch
from .model import DATA_SIGMA, predict_residual, pixels
from .game import FOOD, HEAD, BODY, BG, END, PALETTE
from .probing import BLOCKS

SITES = tuple((b, t) for t in range(3) for b in BLOCKS)
SIGMAS = [
    (5 ** (1 / 7) + (i / 2) * (0.002 ** (1 / 7) - 5 ** (1 / 7))) ** 7 for i in range(3)
]


def seed(*values):
    return int.from_bytes(
        hashlib.sha256("/".join(map(str, values)).encode()).digest()[:8], "little"
    ) % (2**63 - 1)


def euler(net, c, a, x, t):
    s = SIGMAS[t]
    v = SIGMAS[t + 1] if t < 2 else 0.0
    res = predict_residual(net, x, c, a, c.new_full((len(c),), s), c.new_zeros(len(c)))
    den = (DATA_SIGMA**2 / (s * s + DATA_SIGMA**2)) * x + (
        s * DATA_SIGMA / math.sqrt(s * s + DATA_SIGMA**2)
    ) * res
    return x + (x - den) * ((v - s) / s) if v else den.clamp(-1, 1)


def prefixes(net, c, a, noise):
    xs = [noise * SIGMAS[0]]
    for t in range(3):
        xs.append(euler(net, c, a, xs[-1], t))
    return xs


def boards(x):
    im = pixels(x)
    g = im.reshape(len(im), 8, 8, 8, 8, 3).mean((2, 4), dtype=np.float32)
    b = ((g[:, :, :, None, :] - PALETTE) ** 2).sum(-1).argmin(-1).reshape(-1, 64)
    term = (((im[:, :4, :4].astype("f") - PALETTE[END]) ** 2).mean(-1) < 45**2).mean(
        (1, 2)
    ) >= 0.75
    return b, term, im


def repaint(c, old, new, history=False):
    """Only the comparison arm changes input pixels. True palette, no simulator overlay on outputs."""
    out = c.clone()
    pal = torch.as_tensor(PALETTE, dtype=c.dtype, device=c.device) / 127.5 - 1
    for i, (src, dst) in enumerate(zip(old, new)):
        for k, cl in [(src, BG), (dst, FOOD)]:
            y, x = divmod(int(k), 8)
            out[
                i,
                (slice(None) if history else -1),
                :,
                y * 8 : y * 8 + 8,
                x * 8 : x * 8 + 8,
            ] = pal[cl, :, None, None]
    return out


@contextmanager
def capture(net):
    data = {b: [] for b in BLOCKS}
    hooks = [
        getattr(net, b).register_forward_hook(
            lambda mod, args, v, b=b: data[b].append(v)
        )
        for b in BLOCKS
    ]
    try:
        yield data
    finally:
        for h in hooks:
            h.remove()


def tiles(x):
    n, c, h, w = x.shape
    return x.view(n, c, 8, h // 8, 8, w // 8).permute(0, 2, 4, 1, 3, 5)


def learn_difference(z0, z1, ii, src, dst):
    """Symmetrize paired source loss and destination gain in native feature tiles."""
    x, y = tiles(z0), tiles(z1)
    dev = z0.device
    i = torch.as_tensor(ii, device=dev)
    sy, sx = np.divmod(src, 8)
    dy, dx = np.divmod(dst, 8)
    sy, sx, dy, dx = (torch.as_tensor(v, device=dev) for v in (sy, sx, dy, dx))
    return ((y[i, dy, dx] - x[i, dy, dx]) + (x[i, sy, sx] - y[i, sy, sx])).sum(0) / 2


def sites_to_change(base, target, cl):
    changed = []
    for i, (g, dest) in enumerate(zip(base, target)):
        old = np.flatnonzero(g == cl)
        changed.extend((i, int(k), -1) for k in old if k != dest)
        if dest not in old:
            changed.append((i, int(dest), 1))
    return changed


def changes(template, locations, ids, task, b, t, random_direction):
    if not locations:
        return None
    device = template.device
    ind = np.asarray(locations)
    i, k, sign = ind.T
    if random_direction:
        v = np.stack(
            [
                np.random.default_rng(seed("control", task, b, t, ids[j], cell))
                .standard_normal(tuple(template.shape))
                .astype("f")
                for j, cell in zip(i, k)
            ]
        )
        v = torch.as_tensor(v, device=device)
        v = (
            v
            * (template.norm() / v.flatten(1).norm(dim=1).clamp_min(1e-12))[
                :, None, None, None
            ]
        )
    else:
        v = template.expand(len(i), *template.shape)
    return (
        tuple(torch.as_tensor(a, device=device) for a in [i, k // 8, k % 8]),
        v * torch.as_tensor(sign, device=device, dtype=v.dtype)[:, None, None, None],
    )


def intervene(net, c, a, starts, b, t, mod, gain):
    def apply(layer, args, z):
        if mod is None:
            return z
        v = z.clone()
        cells = tiles(v)
        inds, delta = mod
        cells[inds] = cells[inds] + gain * delta
        return v

    h = getattr(net, b).register_forward_hook(apply)
    try:
        x = euler(net, c, a, starts[t], t)
    finally:
        h.remove()
    for nxt in range(t + 1, 3):
        x = euler(net, c, a, x, nxt)
    return x


def measure(output, batch, control=None):
    g, term, images = boards(output)
    ref = batch["ref"]
    raw = batch["raw"]
    dest = batch["target"]
    task = batch["task"]
    cl = HEAD if task == "head" else FOOD
    m = g == cl
    hit = (m.sum(1) == 1) & m[np.arange(len(m)), dest]
    f = g == FOOD
    legal = (f.sum(1) == 1) & ~(f & ((ref == HEAD) | (ref == BODY))).any(1) & ~term
    prot = (BODY, FOOD) if task == "head" else (HEAD, BODY)
    bad = np.logical_or.reduce([(g == c) != (ref == c) for c in prot])
    drift = np.logical_or.reduce([(g == c) != (raw == c) for c in prot]).any(1) | (
        term != batch["rawterm"]
    )
    exact = (g == ref).all(1) & ~term
    body = g == BODY
    rr = ref == BODY
    cols = dict(
        hit=hit,
        legal_food=legal,
        strict=exact,
        protected_ok=~bad.any(1) & ~term,
        protected_changed=drift,
        head_ok=((g == HEAD) == (ref == HEAD)).all(1),
        body_iou=(body & rr).sum(1) / np.maximum((body | rr).sum(1), 1),
        terminal=term,
    )
    if control is not None:
        pc, pt, pi = control
        cols.update(
            same_pixel_board=(g == pc).all(1) & (term == pt),
            pixel_cell_diff=(g != pc).sum(1),
            pixel_rgb_mae=np.abs(images.astype(np.int16) - pi).mean((1, 2, 3)) / 255,
        )
    return cols
