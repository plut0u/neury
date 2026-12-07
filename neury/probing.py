"""Read-only analysis of frozen denoiser features on recorded Snake windows."""

import numpy as np
import torch
from torch.nn.functional import adaptive_avg_pool2d
from .data import Replay
from .game import HEAD, BODY, FOOD, PALETTE
from .model import UNet, generate, pixels
from .train import load

BLOCKS = ("enc", "b0", "b1", "mid", "u1", "u0")
TARGETS = ("current_head", "next_head", "next_food", "next_body")
KEYS = tuple((block, step) for block in BLOCKS for step in range(3))


def frozen(checkpoint, data, device):
    replay = Replay(data, device)
    pk = load(checkpoint)
    if pk["dataset"] != replay.identity or pk["board_size"] != 8:
        raise ValueError("expected the matching 8x8 Snake dataset")
    model = UNet.from_config(pk["config"]).to(device).eval().requires_grad_(False)
    model.load_state_dict(pk["ema"])
    return replay, model, pk["step"]


def event_masks(food, starts):
    """Bit j describes the transition from frame start+j to start+j+1."""
    a = food[starts[:, None] + np.arange(5)]
    changed = (a[:, 1:] != a[:, :-1]).any(-1)
    # A full-board win consumes the last food without spawning another.
    spawned = changed & (a[:, 1:, 0] >= 0)
    bits = (1 << np.arange(4)).astype(np.uint8)
    return changed.astype(np.uint8) @ bits, spawned.astype(np.uint8) @ bits


def window_index(replay, ref_file):
    with np.load(ref_file) as ref:
        if str(ref["manifest"].item()) != replay.identity:
            raise ValueError("simulator state belongs to another dataset")
        food, done = ref["food"], ref["done"]
    offsets = replay.offsets.cpu().numpy()
    parts = {}
    for s, starts in replay.splits.items():
        k = np.sort(starts.cpu().numpy())
        pickup, respawn = event_masks(food, k)
        e = np.searchsorted(offsets[:, 1], k, side="right")
        if not np.all(k + 4 < offsets[e, 1]):
            raise AssertionError("window crosses episode")
        parts[s] = dict(
            start=k,
            episode=e,
            pickup_mask=pickup,
            respawn_mask=respawn,
            terminal=done[k + 4],
        )
    return parts


def select(idx, group="clean"):
    """Default for probe and future edit data: no pickup anywhere, no terminal."""
    mask = idx["pickup_mask"] | idx["respawn_mask"]
    if group == "clean":
        keep = mask == 0
    elif group == "context_only":
        keep = (mask != 0) & ((mask & 8) == 0)
    elif group == "target":
        keep = (mask & 8) != 0
    else:
        raise ValueError(group)
    return idx["start"][keep & ~idx["terminal"]]


def truth(r, starts):
    # Exact nearest-neighbour simulator pixels at the centres of the 8x8 cells.
    idx = torch.as_tensor(starts, device=r.device)
    f = r.frames[idx[:, None] + torch.tensor([3, 4], device=r.device), :, 4::8, 4::8]
    f = f.permute(0, 1, 3, 4, 2).cpu().numpy()
    prev, nxt = f[:, 0], f[:, 1]
    y = np.stack(
        [
            (prev == PALETTE[HEAD]).all(-1),
            (nxt == PALETTE[HEAD]).all(-1),
            (nxt == PALETTE[FOOD]).all(-1),
            (nxt == PALETTE[BODY]).all(-1),
        ],
        -1,
    )
    if not np.all(y[..., :3].sum((1, 2)) == 1):
        raise ValueError("missing or ambiguous simulator label")
    return y.reshape(len(starts), 64, 4)


class Activations:
    """Hooks observe native activations during all three raw Euler evaluations."""

    def __init__(self, net):
        self.net = net

    def __enter__(self):
        self.handles = []
        for name in BLOCKS:

            def record(module, args, out, name=name):
                self.values[name].append(
                    adaptive_avg_pool2d(out, (8, 8)).permute(0, 2, 3, 1).flatten(1, 2)
                )

            self.handles.append(getattr(self.net, name).register_forward_hook(record))
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()

    @torch.inference_mode()
    def sample(self, ctx, acts, rng):
        self.values = {name: [] for name in BLOCKS}
        pred = generate(self.net, ctx, acts, rng)
        assert all(len(v) == 3 for v in self.values.values())
        return {k: self.values[k[0]][k[1]].cpu().numpy() for k in KEYS}, pixels(pred)


class Ridge:
    """Per-cell readout shared across all 64 positions. Intercept is unpenalized."""

    def __init__(self):
        self.n = 0

    def update(self, x, y):
        x = x.reshape(-1, x.shape[-1]).astype(np.float64)
        y = y.reshape(-1, y.shape[-1]).astype(np.float64)
        if not self.n:
            self.sx = np.zeros(x.shape[1])
            self.sy = np.zeros(y.shape[1])
            self.xx = np.zeros((x.shape[1], x.shape[1]))
            self.xy = np.zeros((x.shape[1], y.shape[1]))
        self.n += len(x)
        self.sx += x.sum(0)
        self.sy += y.sum(0)
        self.xx += x.T @ x
        self.xy += x.T @ y

    def fit(self, penalty=0.001):
        mx, my = self.sx / self.n, self.sy / self.n
        cov = self.xx / self.n - np.outer(mx, mx)
        scale = np.maximum(cov.diagonal(), 1e-12) ** 0.5
        cross = self.xy / self.n - np.outer(mx, my)
        constant = cov.diagonal() <= 1e-12 * np.maximum(1, self.xx.diagonal() / self.n)
        cov[constant, :] = 0
        cov[:, constant] = 0
        cross[constant, :] = 0
        w = (
            np.linalg.solve(
                cov / scale[:, None] / scale[None, :] + penalty * np.eye(len(mx)),
                cross / scale[:, None],
            )
            / scale[:, None]
        )
        return w.astype("f"), (my - mx @ w).astype("f")


def body_threshold(score, y):
    x = score.ravel()
    g = y.ravel().astype(int)
    order = np.argsort(-x, kind="stable")
    x = x[order]
    tp = np.cumsum(g[order])
    union = g.sum() + np.arange(1, len(g) + 1) - tp
    ends = np.r_[np.flatnonzero(x[:-1] != x[1:]), len(g) - 1]
    return float(x[ends[(tp[ends] / np.maximum(union[ends], 1)).argmax()]])


def score(p, y, threshold):
    acc = (p[:, :, :3].argmax(1) == y[:, :, :3].argmax(1)).mean(0).tolist()
    body = p[:, :, 3] >= threshold
    return acc + [float((body & y[:, :, 3]).sum() / (body | y[:, :, 3]).sum())]
