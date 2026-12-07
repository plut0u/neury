"""Fit spatial ridge probes and learn paired simulator-branch activation differences."""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

from neury import editing as ed
from neury.data import sha, write_json
from neury.probing import Ridge

from .checkpoint_check import read
from .codec import H, W, ram_labels
from .study_cases import BLOCKS, EVIDENCE, OBJECTS, PLAN, ROOT, parser
from .study_common import actions, capture, cases, chunks, context, draw, model, target

SITES = [(b, t) for b in BLOCKS for t in range(3)]
SHAPES = {"ball": (2, 2, 3), "paddle": (16, 2, 3), "brick": (8, 3, 2)}


def patch_bounds(task, xy, stride):
    w, h, pad = SHAPES[task]
    x, y = xy
    return (
        (x - pad) // stride,
        (y - pad) // stride,
        (w + 2 * pad + 2 * stride - 2) // stride,
        (h + 2 * pad + 2 * stride - 2) // stride,
    )


def patch_parts(task, xy, stride):
    x, y, w, h = patch_bounds(task, xy, stride)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(W // stride, x + w), min(H // stride, y + h)
    if x0 >= x1 or y0 >= y1:
        return None
    return (
        (slice(y0, y1), slice(x0, x1)),
        (slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)),
        (h, w),
    )


def key(task, role, xy, stride, phase=True):
    return (
        task,
        role,
        (xy[1] - 14) // 3 if task == "brick" else 0,
        xy[0] % stride if phase else -1,
        xy[1] % stride if phase else -1,
    )


def features(z, task):
    # Local features shared across 4-pixel position bins or the 108 brick cells.
    if task == "brick":
        xs = (torch.arange(18, device=z.device) * 8 + 4) * 2 / W - 1
        ys = (torch.arange(6, device=z.device) * 3 + 15.5) * 2 / H - 1
        yy, xx = torch.meshgrid(ys, xs, indexing="ij")
        grid = torch.stack((xx, yy), -1).expand(len(z), -1, -1, -1)
        cells = (
            F.grid_sample(z, grid, align_corners=False)
            .permute(0, 2, 3, 1)
            .reshape(len(z), 108, -1)
        )
        rows = (
            torch.eye(6, device=z.device)
            .repeat_interleave(18, 0)
            .expand(len(z), -1, -1)
        )
        return torch.cat((cells, rows), -1).cpu().numpy()
    pooled = F.adaptive_avg_pool2d(z, (22, 36))
    if task == "paddle":
        v = pooled[:, :, 20, :]
        v = torch.cat([v, F.pad(v[:, :, :-1], (1, 0))], 1)
        return v.permute(0, 2, 1).cpu().numpy()
    return pooled.flatten(2).transpose(1, 2).cpu().numpy()


def truth(batch, task, j):
    labels = [d["labels"] for d in batch]
    if task == "brick":
        return np.stack([br[j].flatten() for _, _, br in labels])
    if task == "paddle":
        return np.array([int(p[j]) // 4 for _, p, _ in labels])
    return np.array(
        [
            int(xy[j, 1] // 4 * 36 + xy[j, 0] // 4)
            if 0 <= xy[j, 0] < 144 and 0 <= xy[j, 1] < 88
            else -1
            for xy, _, _ in labels
        ]
    )


def probe_score(y, p, task, cut=0.5):
    if task == "brick":
        v = p >= cut
        pos = float(v[y].mean()) if y.any() else None
        neg = float((~v[~y]).mean()) if (~y).any() else None
        return dict(
            n=len(y),
            accuracy=float((v == y).mean()),
            balanced=(pos + neg) / 2 if pos is not None and neg is not None else None,
            exact=float((v == y).all(1).mean()),
            cut=float(cut),
        )
    ok = y >= 0
    return {
        "n": int(ok.sum()),
        "accuracy": float((p.argmax(1)[ok] == y[ok]).mean()) if ok.any() else None,
    }


def table_image(path, title, columns, data, fmt=".0%", limits=(0, 1)):
    cw, rh = 132, 32
    canvas = Image.new(
        "RGB", (108 + len(columns) * cw, 82 + len(BLOCKS) * rh), "#fafafa"
    )
    d = ImageDraw.Draw(canvas)
    d.font = ImageFont.load_default(size=14)
    d.text((10, 9), title, fill="#18202d")
    for i, c in enumerate(columns):
        d.text((110 + i * cw, 53), c, fill="#18202d")
    for j, b in enumerate(BLOCKS):
        d.text((12, 87 + j * rh), b, fill="#18202d")
        for i, v in enumerate(data[b]):
            f = (
                0
                if v is None
                else np.clip((v - limits[0]) / (limits[1] - limits[0]), 0, 1)
            )
            color = (
                (224, 225, 228)
                if v is None
                else tuple(
                    int(a + (bb - a) * f)
                    for a, bb in zip((240, 246, 247), (33, 117, 136))
                )
            )
            x, y = 107 + i * cw, 80 + j * rh
            d.rectangle((x + 1, y + 1, x + cw - 2, y + rh - 2), fill=color)
            d.text(
                (x + 7, y + 8),
                ("no crossing" if limits[1] == 4 else "n/a") if v is None else format(v, fmt),
                fill="white" if f > 0.62 else "#17202b",
            )
    canvas.save(path)


def challenge():
    q = read(PLAN / "cases.json")["calibration_challenge"]
    assert sha(Path(q["path"])) == q["sha256"]
    with np.load(q["path"]) as z:
        f, r, a = z["frames"], z["ram"], z["actions"]
        return [
            dict(
                start=10**8 + j,
                frames=f[j - 3 : j + 5],
                labels=ram_labels(r[j - 3 : j + 5]),
                actions=a[j - 3 : j + 4],
            )
            for j in q["starts"]
        ]


@torch.inference_mode()
def run():
    net = model()
    train = cases("train")
    val = cases("val")
    test = [d for d in cases("test") if "excluded_prefix" not in d]
    fits = {(obj, b, t): Ridge() for obj in OBJECTS for b, t in SITES}
    accum = {}
    counts = {}
    for n, batch in enumerate(chunks(train, 4)):
        with capture(net) as maps:
            ed.prefixes(net, context(batch, 7), actions(batch, 7), draw(batch, 7))
        for obj in OBJECTS:
            y = truth(batch, obj, 7)
            if obj == "ball":
                sel = np.stack(
                    [
                        np.r_[
                            max(0, int(v)),
                            np.random.default_rng(
                                ed.seed("probe-neg", d["start"])
                            ).choice(792, 31, replace=False),
                        ]
                        for d, v in zip(batch, y)
                    ]
                )
            for b, t in SITES:
                x = features(maps[b][t], obj)
                if obj == "brick":
                    ft = x
                    g = y
                elif obj == "paddle":
                    ft = x
                    g = np.arange(36)[None, :] == y[:, None]
                else:
                    ok = y >= 0
                    ft = x[np.arange(len(x))[:, None], sel][ok]
                    g = (sel == y[:, None])[ok]
                    if not len(ft):
                        continue
                fits[obj, b, t].update(ft, g[..., None])
            good = [(i, d) for i, d in enumerate(batch) if obj in d["targets"]]
            if not good:
                continue
            ids = [i for i, d in good]
            alt = [d for _, d in good]
            with capture(net) as paired:
                ed.prefixes(
                    net,
                    context(alt, 7, obj + "_"),
                    actions(alt, 7, prefix=obj + "_"),
                    draw(alt, 7),
                )
            for b, t in SITES:
                z = maps[b][t]
                stride = W // z.shape[-1]
                delta = (paired[b][t] - z[ids]).cpu().numpy()
                for sample_index, d in enumerate(alt):
                    anchors = [("loss", target(d, obj, 7, False))]
                    if obj != "brick":
                        anchors.append(("gain", target(d, obj, 7)))
                    for role, xy in anchors:
                        parts = patch_parts(obj, xy, stride)
                        if parts is None:
                            continue
                        (ys, xs), (ty, tx), (h, w) = parts
                        for phase in (True, False):
                            k = (b, t, *key(obj, role, xy, stride, phase))
                            if k not in accum:
                                accum[k] = np.zeros((z.shape[1], h, w), np.float64)
                                counts[k] = np.zeros((h, w))
                            accum[k][:, ty, tx] += delta[sample_index, :, ys, xs]
                            counts[k][ty, tx] += 1
        if n % 25 == 0:
            print("fit batches", n, flush=True)
    templates = {
        k: torch.from_numpy((v / np.maximum(counts[k], 1)).astype("f"))
        for k, v in accum.items()
    }
    torch.save(templates, ROOT / "templates.pt")
    weights = {k: v.fit() for k, v in fits.items()}
    cuts = {}
    report = {}
    copy_scores = {}
    for split, data in [
        ("val", val),
        ("test", test),
        ("events", cases("events")),
        ("above_calibration", challenge()),
    ]:
        copy_scores[split] = {}
        for obj in OBJECTS:
            y, prior = truth(data, obj, 7), truth(data, obj, 6)
            if obj == "brick":
                copy_scores[split][obj] = probe_score(y, prior.astype(float), obj)
            else:
                ok = y >= 0
                copy_scores[split][obj] = dict(
                    n=int(ok.sum()),
                    accuracy=float((prior[ok] == y[ok]).mean()) if ok.any() else None,
                )
        preds = {k: [] for k in weights}
        for batch in chunks(data, 4):
            with capture(net) as m:
                ed.prefixes(net, context(batch, 7), actions(batch, 7), draw(batch, 7))
            for (obj, b, t), (w, a) in weights.items():
                preds[obj, b, t].append((features(m[b][t], obj) @ w + a)[..., 0])
        scores = {}
        for (obj, b, t), p in preds.items():
            p = np.concatenate(p)
            y = truth(data, obj, 7)
            if obj == "brick" and split == "val":
                cs = np.unique(np.quantile(p, np.linspace(0, 1, 201)))
                cuts[b, t] = float(
                    max(cs, key=lambda c: probe_score(y, p, obj, c)["balanced"])
                )
            scores[f"{obj}/{b}/{t + 1}"] = probe_score(y, p, obj, cuts.get((b, t), 0.5))
        report[split] = scores
        if split == "test":
            for obj in OBJECTS:
                metric = "balanced" if obj == "brick" else "accuracy"
                table_image(
                    EVIDENCE / f"probe-{obj}.png",
                    f"Breakout {obj} probe · held-out {metric}",
                    ["Step 1", "Step 2", "Step 3"],
                    {
                        b: [scores[f"{obj}/{b}/{t + 1}"][metric] for t in range(3)]
                        for b in BLOCKS
                    },
                )
    write_json(EVIDENCE / "probe-copy-controls.json", copy_scores)
    write_json(EVIDENCE / "probes.json", report)
    print("Probe heatmaps and training templates ready", flush=True)


if __name__ == "__main__":
    parser().parse_args()
    run()
