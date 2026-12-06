"""Held-out diagnostics. Raw predictions are never corrected for play or rollout."""

import json
from pathlib import Path
import numpy as np
import torch
from .data import Replay, write_json
from .game import PALETTE, HEAD, BODY, FOOD, DIR, terminal
from .model import UNet, generate, pixels, append_frame
from .train import amp, load, generator


def classify(rgb):
    return np.square(rgb[..., None, :].astype(np.float32) - PALETTE).sum(-1).argmin(-1)


def grid(rgb, n):
    bounds = (np.arange(n) * 64 + n - 1) // n
    size = np.diff(np.r_[bounds, 64])
    sums = np.add.reduceat(
        np.add.reduceat(rgb.astype(np.float32), bounds, axis=0), bounds, axis=1
    )
    return classify(sums / (size[:, None, None] * size[None, :, None]))


def locate(g):
    pts = np.argwhere(g == HEAD)
    return tuple(map(int, pts[0])) if len(pts) == 1 else None


def direction(p, q):
    if p is None or q is None:
        return None
    delta = (q[0] - p[0], q[1] - p[1])
    return DIR.index(delta) if delta in DIR else None


def connected(g):
    head = locate(g)
    if head is None or (g == FOOD).sum() != 1 or (g == BODY).sum() < 2:
        return False
    cells = set(map(tuple, np.argwhere((g == HEAD) | (g == BODY))))
    reached, queue = {head}, [head]
    while queue:
        y, x = queue.pop()
        for dy, dx in DIR:
            pt = (y + dy, x + dx)
            if pt in cells and pt not in reached:
                reached.add(pt)
                queue.append(pt)
    return reached == cells


def get_img(r, k):
    return r.frames[k].permute(1, 2, 0).cpu().numpy()


def batches(data, n):
    for i in range(0, len(data), n):
        yield data[i : i + n]


@torch.inference_mode()
def diagnostics(net, r, clips):
    if clips < 1:
        raise ValueError("clips must be positive")
    size, dev = r.m["board_size"], r.device
    random = np.random.default_rng(730)
    rng = generator(dev, 904)
    starts = r.splits["test"].cpu().numpy()

    def pred(ctx, acts, initial=None):
        with amp(dev):
            return generate(net, ctx, acts, rng, initial)

    def idx(a):
        return torch.tensor(a, device=dev, dtype=torch.long)

    def drawpool(pool, n):
        return (
            random.choice(pool, min(len(pool), n), replace=False).tolist()
            if len(pool)
            else []
        )

    # Branch only when all three distinct commands produce safe, deterministic heads.
    branches, truth, choices = [], [], []
    for k in drawpool(starts, max(512, clips * 24)):
        fr = get_img(r, k + 3)
        g = grid(fr, size)
        p = locate(g)
        facing = direction(locate(grid(get_img(r, k + 2), size)), p)
        if facing is None:
            continue
        acts = [facing, (facing - 1) % 4, (facing + 1) % 4]
        dests = [(p[0] + DIR[a][0], p[1] + DIR[a][1]) for a in acts]
        if all(0 <= y < size and 0 <= x < size and g[y, x] == 0 for y, x in dests):
            branches.append(k)
            truth.extend(dests)
            choices.extend(acts)
        if len(branches) >= clips:
            break
    guesses = []
    for ids in batches(list(range(len(branches))), 8):
        c, a, _ = r.window(idx([branches[i] for i in ids]))
        noise = torch.randn((len(ids), 3, 64, 64), generator=rng, device=dev)
        aa = a.repeat_interleave(3, 0)
        aa[:, -1] = idx([choices[i * 3 + j] for i in ids for j in range(3)])
        out = pred(c.repeat_interleave(3, 0), aa, noise.repeat_interleave(3, 0))
        guesses.extend(locate(grid(im, size)) for im in pixels(out))
    shuffled = [guesses[(i // 3) * 3 + (i + 1) % 3] for i in range(len(guesses))]

    def correct(xs):
        return sum(a == b for a, b in zip(xs, truth)) / len(xs) if xs else None

    report = dict(
        test_episodes=len(r.episodes["test"]),
        branch_contexts=len(branches),
        action_head_accuracy=correct(guesses),
        shuffled_action_accuracy=correct(shuffled),
    )

    # Evaluate one-step foreground precisely on nonterminal, non-respawn windows.
    good = []
    for k in drawpool(starts, max(256, clips * 4)):
        p, q = get_img(r, k + 3), get_img(r, k + 4)
        if not terminal(q) and np.array_equal(
            grid(p, size) == FOOD, grid(q, size) == FOOD
        ):
            good.append(k)
        if len(good) >= clips:
            break

    def sums():
        return np.zeros((3, 2), dtype=np.int64)

    totals = {"model": sums(), "copy_last": sums()}
    for chunk in batches(good, 8):
        c, a, t = r.window(idx(chunk))
        for real, mod, copy in zip(pixels(t), pixels(pred(c, a)), pixels(c[:, -1])):
            truth_pix = classify(real)
            for label, im in [("model", mod), ("copy_last", copy)]:
                est = classify(im)
                for j, kls in enumerate((HEAD, BODY, FOOD)):
                    yes, no = truth_pix == kls, est == kls
                    totals[label][j] += [(yes & no).sum(), (yes | no).sum()]
    report["foreground_windows"] = len(good)
    for label, total in totals.items():
        scores = [float(i / u) if u else None for i, u in total]
        report[label + "_iou"] = dict(zip(("head", "body", "food"), scores))
        report[label + "_mean_iou"] = (
            np.mean(scores).item() if None not in scores else None
        )

    # Sample held-out starts for which the real trajectory survives all 32 moves.
    safe = [k for s, e in r.episodes["test"] for k in range(s, e - 36)]
    seq = drawpool(safe, clips)
    valid = {1: 0, 8: 0, 32: 0}
    for chunk in batches(seq, 8):
        ss = idx(chunk)
        ctx, _, _ = r.window(ss)
        last = [locate(grid(im, size)) for im in pixels(ctx[:, -1])]
        face = [
            direction(locate(grid(im, size)), pt)
            for im, pt in zip(pixels(ctx[:, -2]), last)
        ]
        alive = [True] * len(chunk)
        for h in range(1, 33):
            acts = r.actions[(ss + h - 1)[:, None] + r.steps]
            nxt = pred(ctx, acts)
            for i, (im, a) in enumerate(zip(pixels(nxt), acts[:, -1].tolist())):
                g = grid(im, size)
                pos = locate(g)
                move = direction(last[i], pos)
                expected = (
                    face[i] if face[i] is not None and a == (face[i] + 2) % 4 else a
                )
                alive[i] &= not terminal(im) and connected(g) and move == expected
                face[i], last[i] = move, pos
            if h in valid:
                valid[h] += sum(alive)
            ctx = append_frame(ctx, nxt)
    report["safe_clips"] = len(seq)
    report["valid_through_move"] = {
        str(h): v / len(seq) if seq else None for h, v in valid.items()
    }
    # Evaluate one-step terminal detection on balanced real terminal/nonterminal targets.
    positives = [e - 5 for s, e in r.episodes["test"]]
    set_pos = set(positives)
    negatives = [int(k) for k in starts if int(k) not in set_pos]
    for label, pool in [("terminal", positives), ("nonterminal", negatives)]:
        sample = drawpool(pool, clips)
        detected = 0
        for chunk in batches(sample, 8):
            c, a, _ = r.window(idx(chunk))
            detected += sum(map(terminal, pixels(pred(c, a))))
        report[label + "_cases"] = len(sample)
        report[
            "missed_terminal_rate" if label == "terminal" else "false_terminal_rate"
        ] = (
            (
                1 - detected / len(sample)
                if label == "terminal"
                else detected / len(sample)
            )
            if sample
            else None
        )
    return report


def evaluate_checkpoint(a, d):
    pk = load(a.checkpoint)
    r = Replay(a.data or pk["config"]["data"], d)
    if pk["dataset"] != r.identity:
        raise ValueError("checkpoint dataset mismatch")
    net = UNet(pk["config"]["widths"]).to(d).eval()
    net.load_state_dict(pk["ema"])
    report = diagnostics(net, r, a.clips)
    report.update(step=pk["step"], dataset=r.identity)
    out = Path(a.out or Path(a.checkpoint).parent)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "diagnostics.json", report)
    print(json.dumps(report, indent=2))
