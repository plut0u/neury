"""One-edit head trajectory ablations. All arms use the identical newest latent-edit output."""

import argparse, csv, gzip
from pathlib import Path
import numpy as np
import torch
from edit_snake import Study, read, chunks
from persist_edits import Batch, position
from neury.editing import boards
from neury.game import HEAD, BODY, PALETTE, DIR
from neury.data import write_json, sha

ARMS = (
    "natural",
    "shape_only",
    "motion_marker",
    "motion_real",
    "wrong_marker",
    "natural_action",
    "motion_marker_action",
)
H = (1, 4, 8, 16, 32)


def recolour(fr, cell, label):
    y, x = divmod(int(cell), 8)
    fr[:, 8 * y : 8 * y + 8, 8 * x : 8 * x + 8] = (
        torch.as_tensor(PALETTE[label], dtype=fr.dtype, device=fr.device)[:, None, None]
        / 127.5
        - 1
    )


def remap(ctx, mode, prev, wanted):
    """Older two neutral silhouettes and one variable predecessor, with identical newest tensor."""
    if mode == "natural_stall":
        out = ctx.clone()
        out[:, -2] = ctx[:, -1]
        return out
    if mode.startswith("natural"):
        return ctx
    out = ctx.clone()
    g = boards(ctx[:, -1])[0]
    for i, (p, q) in enumerate(zip(prev, wanted)):
        assert np.sum(g[i] == HEAD) == 1 and g[i, q] == HEAD and g[i, p] == BODY
        # Oldest two slots: one identical, headless occupied silhouette in every synthetic arm.
        for j in (0, 1, 2):
            out[i, j] = ctx[i, -1]
        for j in (0, 1):
            recolour(out[i, j], q, BODY)
        if mode == "motion_real":
            out[i, 2] = ctx[i, 2]
        elif mode in ("motion_marker", "motion_marker_action", "wrong_marker"):
            other = (
                int(p)
                if mode != "wrong_marker"
                else int(next(v for v in np.flatnonzero(g[i] == BODY) if v != p))
            )
            recolour(out[i, 2], q, BODY)
            recolour(out[i, 2], other, HEAD)
        elif mode not in ("shape_only", "shape_only_action"):
            raise ValueError(mode)
    assert torch.equal(ctx[:, -1], out[:, -1])
    return out


def xy(v):
    return divmod(int(v), 8)


def vec(old, new):
    if min(old, new) < 0:
        return (99, 99)
    y, x = xy(old)
    yy, xx = xy(new)
    return (yy - y, xx - x)


def one_group(s, refs, selected, task_items, T, cfg, writer, audits, arms):
    part = [task_items[i] for i in selected]
    ref = {k: refs[k][selected] for k in refs.files}
    b, t = cfg["primary"]
    key = f"{b}.{t + 1}"
    batch = Batch(s, part, ref, "head", T, cfg["gains"][key], (b, t), [])
    initial, done, _ = batch.step(batch.c, np.zeros(len(part), bool), 1, True)
    prev = position(boards(initial[:, -2])[0], HEAD)
    newest = position(boards(initial[:, -1])[0], HEAD)
    assert np.array_equal(newest, ref["chead"][:, 0])
    assert not done.any()
    alt = np.array([v["alt_action"] for v in part])
    assert all(vec(p, q) == DIR[a] for p, q, a in zip(prev, newest, alt))
    natural_act = batch.acts.clone()
    for mode in arms:
        c = remap(initial, mode, prev, newest)
        batch.acts = natural_act.clone()
        if mode.endswith("_action"):
            # Repair only the stored edit-time command. Do not use it to generate frame one.
            batch.acts[:, 3] = torch.tensor(alt, device=s.d)
        seq, _, _ = batch.path(c, done.copy(), 2, 33)
        old = newest.copy()
        for h, r in enumerate(seq, 1):
            board = r["g"]
            p = position(board, HEAD)
            nheads = (board == HEAD).sum(1)
            cf = ref["chead"][:, h]
            f = ref["fhead"][:, h]
            for i, v in enumerate(part):
                dv = vec(old[i], p[i])
                expected = vec(ref["chead"][i, h - 1], cf[i])
                fact = vec(ref["fhead"][i, h - 1], f[i])
                y, x = xy(cf[i])
                py, px = xy(p[i])
                offset = (py - y, px - x)
                writer.writerow(
                    dict(
                        start=v["start"],
                        episode=v["episode"],
                        group=v["group"],
                        pickup_mask=v["pickup_mask"],
                        arm=mode,
                        h=h,
                        pred=int(p[i]),
                        cf=int(cf[i]),
                        factual=int(f[i]),
                        head_count=int(nheads[i]),
                        head_cells=";".join(map(str, np.flatnonzero(board[i] == HEAD))),
                        decoded_board="".join(map(str, board[i]))
                        if mode == "natural"
                        else "",
                        terminal=int(r["done"][i]),
                        correct=int(p[i] == cf[i] and not r["done"][i]),
                        full=int(
                            np.array_equal(board[i], ref["cboard"][i, h])
                            and not r["done"][i]
                        ),
                        factual_match=int(p[i] == f[i] and not r["done"][i]),
                        prev_model=int(old[i]),
                        prev_cf=int(ref["chead"][i, h - 1]),
                        dy=offset[0] if p[i] >= 0 else "",
                        dx=offset[1] if p[i] >= 0 else "",
                        manhattan=sum(map(abs, offset)) if p[i] >= 0 else "",
                        actual_move=str(dv),
                        expected_move=str(expected),
                        factual_move=str(fact),
                        requested=int(ref["actions"][i, h]),
                        requested_move=str(DIR[ref["actions"][i, h]]),
                        edit_action=int(v["action"]),
                        alt_action=int(alt[i]),
                    )
                )
            old = p.copy()
    audits.extend(
        [
            dict(start=v["start"], prev=int(p), new=int(q), action=int(a))
            for v, p, q, a in zip(part, prev, newest, alt)
        ]
    )


@torch.inference_mode()
def main(a):
    a.results.mkdir(parents=True, exist_ok=True)
    s = Study(a)
    safe = a.persistence / "head-safe"
    c = read(safe / "cohorts.json")["cases"]
    refs = np.load(safe / "references.npz")
    cfg = read(a.out / "head-settings.json")
    b, t = cfg["primary"]
    with np.load(a.out / "head-templates.npz") as z:
        T = torch.tensor(z[f"{b}.{t + 1}"], device=s.d)
    arms = ("shape_only_action", "natural_stall", "natural") if a.supplement else ARMS
    name = "motion-extra" if a.supplement else "motion"
    fields = "start episode group pickup_mask arm h pred cf factual head_count head_cells decoded_board terminal correct full factual_match prev_model prev_cf dy dx manhattan actual_move expected_move factual_move requested requested_move edit_action alt_action".split()
    audits = []
    with (a.results / (name + "-cases.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for ch in chunks(list(range(len(c))), 8):
            one_group(s, refs, ch, c, T, cfg, w, audits, arms)
            f.flush()
            print("Audited head histories:", len(audits), "/", len(c), flush=True)
    with (a.results / (name + "-cases.csv")).open() as f:
        rows = list(csv.DictReader(f))
    with gzip.open(safe / "paired.csv.gz", "rt") as f:
        hist = {
            (int(v["start"]), int(v["h"])): int(v["target"])
            for v in csv.DictReader(f)
            if v["mode"] == "consecutive" and v["k"] == "1" and v["h"] != "0"
        }
    raw = {
        (int(v["start"]), int(v["h"])): int(v["correct"])
        for v in rows
        if v["arm"] == "natural" and int(v["h"]) in H
    }
    assert raw == hist
    scores = {}
    for group in ("clean", "history", "target"):
        scores[group] = {}
        for mode in arms:
            rr = [v for v in rows if v["arm"] == mode and v["group"] == group]
            scores[group][mode] = {}
            for h in H:
                xx = [v for v in rr if int(v["h"]) == h]
                n = len(xx)
                scores[group][mode][h] = dict(
                    n=n,
                    correct=sum(int(x["correct"]) for x in xx),
                    full=sum(int(x["full"]) for x in xx),
                    terminal=sum(int(x["terminal"]) for x in xx),
                    snap=sum(int(x["factual_match"]) for x in xx),
                )
    assert sha(s.ck) == s.B["checkpoint_sha256"]
    write_json(
        a.results / (name + ".json"),
        dict(
            arms=arms,
            scores=scores,
            geometry=audits,
            reproduced_all_historical_horizons=True,
            respawn_retries=0,
            denoising_steps=3,
        ),
    )
    print(
        "Clean hits at +32:",
        {k: v[32]["correct"] for k, v in scores["clean"].items()},
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("baseline", "out", "probes", "persistence", "results"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data/snake")
    p.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    p.add_argument("--denoising-steps", type=int, choices=[3], required=True)
    return p


if __name__ == "__main__":
    p = parser()
    p.add_argument("--supplement", action="store_true")
    main(p.parse_args())
