"""Fit spatial linear probes on clean training windows of the frozen Snake model."""

import argparse
from pathlib import Path
import json, subprocess
import numpy as np
import torch
from neury.data import sha, write_json
from neury.probing import (
    BLOCKS,
    KEYS,
    TARGETS,
    Activations,
    Ridge,
    body_threshold,
    frozen,
    score,
    select,
    truth,
    window_index,
)
from neury.train import generator
from neury.evaluation import grid
from neury.game import HEAD, FOOD, BODY


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data/snake")
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    a = p.parse_args()
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / "probe-results.json").exists():
        raise FileExistsError("choose a fresh output directory")
    base = json.loads((a.baseline / "baseline.json").read_text())
    ident = sha(Path(a.checkpoint))
    assert (
        ident == base["checkpoint_sha256"]
        and sha(a.baseline / "simulator.npz") == base["artifacts"]["simulator.npz"]
    )
    r, net, step = frozen(a.checkpoint, a.data, torch.device("mps"))
    index = window_index(r, a.baseline / "simulator.npz")
    np.savez_compressed(
        out / "window-index.npz",
        **{s + "_" + k: v for s, d in index.items() for k, v in d.items()},
    )
    np.savez_compressed(
        out / "clean-windows.npz", **{s: select(idx) for s, idx in index.items()}
    )
    for s, t in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert set(index[s]["episode"]).isdisjoint(index[t]["episode"])
    rng = np.random.default_rng(7419)
    splits = {}
    for key, split, group, count in [
        ("train", "train", "clean", 2048),
        ("val", "val", "clean", 512),
        ("clean", "test", "clean", 768),
        ("context_only", "test", "context_only", 512),
        ("target", "test", "target", 1000),
    ]:
        pool = select(index[split], group)
        splits[key] = rng.choice(pool, min(len(pool), count), replace=False)
    np.savez_compressed(out / "probe-starts.npz", **splits)
    rows = {}
    controls = {}
    measures = {}
    food_alignment = {}
    counts = {
        s: {
            "all": len(x["start"]),
            "terminal": int(x["terminal"].sum()),
            **{g: len(select(x, g)) for g in ("clean", "context_only", "target")},
            "target_and_context_live": int(
                (
                    (x["pickup_mask"] & 8 != 0)
                    & (x["pickup_mask"] & 7 != 0)
                    & ~x["terminal"]
                ).sum()
            ),
        }
        for s, x in index.items()
    }
    sums = {k: Ridge() for k in KEYS}
    bs = 16
    with Activations(net) as taps:
        tr = splits["train"]
        shuffle = np.roll(tr, 1)
        noise = generator(r.device, 831)
        for j in range(0, len(tr), bs):
            ids = tr[j : j + bs]
            c, acts, _ = r.window(torch.tensor(ids, device=r.device))
            features, _ = taps.sample(c, acts, noise)
            labels = np.concatenate(
                [truth(r, ids), truth(r, shuffle[j : j + bs])], axis=-1
            )
            for k in KEYS:
                sums[k].update(features[k], labels)
        fits = {k: sums[k].fit() for k in KEYS}
        np.savez_compressed(
            out / "readouts.npz",
            **{
                f"{b}_{t}_{n}": v
                for (b, t), wb in fits.items()
                for n, v in zip(["weights", "intercept"], wb)
            },
        )
        print("Fit 18 shared spatial readouts on", len(tr), "clean windows", flush=True)
        for si, kind in enumerate(["val", "clean", "context_only", "target"]):
            ids = splits[kind]
            y = truth(r, ids)
            preds = {k: [] for k in KEYS}
            raw = []
            noise = generator(r.device, 832 + si)
            for j in range(0, len(ids), bs):
                idx = torch.tensor(ids[j : j + bs], device=r.device)
                c, acts, _ = r.window(idx)
                features, imgs = taps.sample(c, acts, noise)
                for k, (w, b) in fits.items():
                    preds[k].append(features[k] @ w + b)
                raw.extend(grid(im, 8).ravel() for im in imgs)
            preds = {k: np.concatenate(v) for k, v in preds.items()}
            if kind == "val":
                thresholds = {
                    k: [body_threshold(p[:, :, i], y[:, :, 3]) for i in (3, 7)]
                    for k, p in preds.items()
                }

            def measure(k, offset):
                return score(
                    preds[k][:, :, offset : offset + 4], y, thresholds[k][offset // 4]
                )

            for dest, offset in ((rows, 0), (controls, 4)):
                dest[kind] = {f"{b}.{t + 1}": measure((b, t), offset) for b, t in KEYS}
            raw = np.stack(raw)
            rr = {}
            for target, col, cl in [("next_head", 1, HEAD), ("next_food", 2, FOOD)]:
                mask = raw == cl
                rr[target] = float(
                    (
                        (mask.sum(1) == 1) & (mask.argmax(1) == y[:, :, col].argmax(1))
                    ).mean()
                )
            rr["next_body"] = float(
                ((raw == BODY) & y[:, :, 3]).sum() / ((raw == BODY) | y[:, :, 3]).sum()
            )
            # Score the model's own sampled coordinate separately from the arbitrary
            # simulator respawn. Ambiguous and occupied locations do not count as coverage.
            fp = raw == FOOD
            point = fp.argmax(1)
            sample = np.arange(len(ids))
            legal = (fp.sum(1) == 1) & ~y[sample, point, 1] & ~y[sample, point, 3]
            assert legal.any()
            food_alignment[kind] = dict(
                legal=int(legal.sum()),
                total=len(ids),
                blocks={
                    f"{b}.{t + 1}": dict(
                        model=float(
                            (z[:, :, 2].argmax(1)[legal] == point[legal]).mean()
                        ),
                        simulator=float(
                            (
                                z[:, :, 2].argmax(1)[legal]
                                == y[:, :, 2].argmax(1)[legal]
                            ).mean()
                        ),
                    )
                    for (b, t), z in preds.items()
                },
            )
            if kind == "val":
                best = {
                    name: max(KEYS, key=lambda k: rows[kind][f"{k[0]}.{k[1] + 1}"][i])
                    for i, name in enumerate(TARGETS)
                }
            # First test window in seeded draw order, irrespective of predictions.
            if kind != "val":
                scores = np.stack(
                    [preds[best[name]][0, :, i] for i, name in enumerate(TARGETS)]
                )
                np.savez_compressed(
                    out / f"example-{kind}.npz",
                    start=ids[0],
                    truth=y[0].T,
                    scores=scores,
                    context=r.frames[int(ids[0]) + 3].permute(1, 2, 0).cpu().numpy(),
                    target=r.frames[int(ids[0]) + 4].permute(1, 2, 0).cpu().numpy(),
                )
            idxset = index["val" if kind == "val" else "test"]
            measures[kind] = dict(
                n=len(ids),
                episodes=len(
                    np.unique(idxset["episode"][np.searchsorted(idxset["start"], ids)])
                ),
                raw=rr,
                copy_last_food=float(
                    (
                        truth(r, ids)[:, :, 2].argmax(1)
                        == (
                            r.frames[
                                torch.tensor(ids + 3, device=r.device), 0, 4::8, 4::8
                            ]
                            .cpu()
                            .numpy()
                            .reshape(len(ids), 64)
                            == 255
                        ).argmax(1)
                    ).mean()
                ),
            )
            print(kind, len(ids), rr, flush=True)
    assert sha(Path(a.checkpoint)) == ident
    write_json(
        out / "probe-results.json",
        dict(
            checkpoint_sha256=ident,
            step=step,
            manifest=r.identity,
            baseline=base["baseline_id"],
            base_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            device="M2 MPS FP32",
            respawn_retries=0,
            targets=TARGETS,
            blocks=BLOCKS,
            steps=3,
            masks="bits 0..3 encode four transitions. Exclude terminal targets. Clean = pickup_mask | respawn_mask equals zero.",
            full_index=counts,
            sampled={k: len(v) for k, v in splits.items()},
            seed=7419,
            batch=bs,
            ridge=0.001,
            thresholds={f"{b}.{t + 1}": v for (b, t), v in thresholds.items()},
            validation_selected=best,
            measures=measures,
            food_alignment=food_alignment,
            metrics=rows,
            shuffled_train_control=controls,
        ),
    )


if __name__ == "__main__":
    main()
