"""Measure the relative size of the saved interventions and visualize the single edited move."""

import argparse, csv
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw
from edit_snake import Study, chunks, read
from neury.editing import (
    SITES,
    capture,
    tiles,
    sites_to_change,
    changes,
    prefixes,
    intervene,
    boards,
)
from neury.game import FOOD, HEAD, PALETTE
from neury.data import write_json, sha
from plot_probes import label


def preview(path, frames, task, k, target):
    imgs = []
    for t, tri in enumerate(frames):
        im = Image.new("RGB", (624, 252), "#162330")
        d = ImageDraw.Draw(im)
        label(
            d,
            (12, 5),
            f"{task}   /   window {k}   /   target {divmod(target, 8)}",
            15,
            "white",
            True,
        )
        label(
            d,
            (480, 6),
            "EDITED MOVE" if t == 4 else f"CONTEXT {t + 1}/4",
            14,
            "#f6cf82",
            True,
        )
        for i, (f, title) in enumerate(
            zip(tri, ("Unedited model", "Edited model", "Simulator · edited state"))
        ):
            x = 9 + i * 206
            im.paste(
                Image.fromarray(f).resize((192, 192), Image.Resampling.NEAREST), (x, 32)
            )
            label(d, (x, 229), title, 14, "white")
        imgs.append(im)
    imgs[0].save(
        path,
        save_all=True,
        append_images=imgs[1:],
        duration=[320, 320, 320, 500, 1300],
        loop=0,
        disposal=2,
    )
    with Image.open(path) as im:
        assert im.n_frames == 5
        for j in range(5):
            im.seek(j)
            im.load()


@torch.inference_mode()
def main(a):
    root = a.results
    root.mkdir(parents=True, exist_ok=True)
    s = Study(a)
    rows = []
    gifs = []
    summary = []
    for task, cl in [("respawn", FOOD), ("head", HEAD)]:
        cfg = read(a.out / f"{task}-settings.json")
        b0, t0 = cfg["primary"]
        items = [
            v
            for v in s.cases
            if v["task"] == task and v["split"] == "test" and v["map"]
        ]
        with np.load(a.out / f"{task}-templates.npz") as f:
            T = {k: torch.as_tensor(f[k], device=s.d) for k in f}
        printed = set()
        for part in chunks(items, 16):
            ids, c, acts, nz = s.inputs(part, "raw")
            with capture(s.m) as z:
                xs = prefixes(s.m, c, acts, nz)
            g, _, rgb = boards(xs[-1])
            tar = [x["target"] for x in part]
            changed = sites_to_change(g, tar, cl)
            counts = np.bincount(
                [i for i, k, sgn in changed], minlength=len(part)
            ).astype(int)
            for b, t in SITES:
                k = f"{b}.{t + 1}"
                gain = cfg["gains"][k]
                h = z[b][t]
                whole = h.flatten(1).norm(dim=1).cpu().numpy()
                loc = (
                    tiles(h)
                    .square()
                    .sum((3, 4, 5))
                    .cpu()
                    .numpy()
                    .reshape(len(part), 64)
                )
                support = np.zeros(len(part))
                for i, pos, sign in changed:
                    support[i] += loc[i, pos]
                support = np.sqrt(support)
                d = np.sqrt(counts) * float(T[k].norm()) * gain
                for j, v in enumerate(part):
                    rows.append(
                        dict(
                            task=task,
                            group=v["group"],
                            start=v["start"],
                            site=k,
                            n_tiles=int(counts[j]),
                            edit_norm=float(d[j]),
                            activation=float(whole[j]),
                            support=float(support[j]),
                            rel=float(d[j] / whole[j]),
                            rel_support=float(d[j] / support[j])
                            if counts[j] and support[j]
                            else None,
                        )
                    )
            if len(printed) < 5:
                name = f"{b0}.{t0 + 1}"
                mod = changes(T[name], changed, ids, task, b0, t0, False)
                ed = boards(
                    intervene(s.m, c, acts, xs, b0, t0, mod, cfg["gains"][name])
                )[2]
                for j, v in enumerate(part):
                    if len(printed) >= 5:
                        break
                    if v["episode"] in printed:
                        continue
                    printed.add(v["episode"])
                    fr = (
                        s.r.frames[v["start"] : v["start"] + 4]
                        .permute(0, 2, 3, 1)
                        .cpu()
                        .numpy()
                    )
                    ref = (
                        PALETTE[np.array(list(map(int, v["ref"]))).reshape(8, 8)]
                        .repeat(8, 0)
                        .repeat(8, 1)
                    )
                    frames = [(x, x, x) for x in fr] + [(rgb[j], ed[j], ref)]
                    file = f"check-{task}-{len(printed)}-{v['start']}.gif"
                    preview(root / file, frames, task, v["start"], v["target"])
                    gifs.append(
                        dict(
                            task=task,
                            file=file,
                            start=v["start"],
                            episode=v["episode"],
                            group=v["group"],
                            target=v["target"],
                            sha256=sha(root / file),
                        )
                    )
        results = read(a.out / "results.json")[task]["panels"]["map"]
        for group in sorted({v["group"] for v in items}):
            data = results[group]
            for b, t in SITES:
                k = f"{b}.{t + 1}"
                rr = [
                    v
                    for v in rows
                    if v["task"] == task and v["group"] == group and v["site"] == k
                ]
                med = lambda field: (
                    float(np.median([v[field] for v in rr if v[field] is not None]))
                    if any(v[field] is not None for v in rr)
                    else 0.0
                )
                summary.append(
                    dict(
                        task=task,
                        group=group,
                        site=k,
                        n=len(rr),
                        hit=data["sites"][k]["edit"]["hit"],
                        raw_hit=data["raw"]["hit"],
                        random_hit=data["sites"][k]["random"]["hit"],
                        edit_norm_median=med("edit_norm"),
                        activation_norm_median=med("activation"),
                        median_relative=med("rel"),
                        median_local_relative=med("rel_support"),
                    )
                )
    for file, data in [("norm-cases.csv", rows), ("norm-sites.csv", summary)]:
        with (root / file).open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=data[0])
            wr.writeheader()
            wr.writerows(data)
    write_json(
        root / "checks.json",
        dict(checkpoint=s.B["checkpoint_sha256"], sites=summary, gifs=gifs),
    )
    print(
        "All native activation norms measured; 10 five-frame comparisons verified.",
        flush=True,
    )


def args():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("baseline", "probes", "out", "results"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", default="data/snake")
    p.add_argument("--respawn-retries", required=True, type=int, choices=[0])
    p.add_argument("--denoising-steps", required=True, type=int, choices=[3])
    return p.parse_args()


if __name__ == "__main__":
    main(args())
