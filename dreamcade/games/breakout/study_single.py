"""Validation dose selection followed by paired held-out, single-step activation edits."""

import numpy as np
import torch

from neury import editing as ed
from neury.data import sha, write_json
from neury.model import pixels

from .codec import RED, H, W
from .study_cases import DOSES, OBJECTS
from .study_common import (
    BLOCKS,
    CK,
    DEVICE,
    EVIDENCE,
    ROOT,
    actions,
    capture,
    cases,
    chunks,
    context,
    draw,
    model,
    observe,
    parser,
    read,
    score,
    target,
)
from .study_probes import SITES, key, patch_parts, table_image


class Editor:
    def __init__(self):
        self.net = model()
        self.templates = torch.load(
            ROOT / "templates.pt", map_location="cpu", weights_only=True
        )

    def template(self, b, t, obj, role, xy, stride):
        for phase in (True, False):
            k = (b, t, *key(obj, role, xy, stride, phase))
            if k in self.templates:
                return self.templates[k].numpy()
        # An unrepresented brick row can borrow the nearest learned row.
        keys = [
            k
            for k in self.templates
            if k[:4] == (b, t, obj, role) and k[-2:] == (-1, -1)
        ]
        return (
            self.templates[
                min(keys, key=lambda k: abs(k[4] - (xy[1] - 14) // 3))
            ].numpy()
            if keys
            else None
        )

    def direction(self, z, batch, obs, obj, j, b, t, random=False):
        n, ch, h, w = z.shape
        stride = W // w
        field = np.zeros((n, ch, h, w), np.float32)
        support = np.zeros((n, 1, h, w), bool)
        for i, (d, o) in enumerate(zip(batch, obs)):
            dest = target(d, obj, j)
            if obj == "brick":
                r, c = d["targets"][obj]
                loc = [("loss", dest)] if o["wall"][r, c] else []
            else:
                src = (
                    o["balls"] if obj == "ball" else [(p[0], 80) for p in o["paddles"]]
                )
                # A natural exact installation is retained. Ambiguous outputs stay in the cohort.
                loc = [("loss", s) for s in src if tuple(s) != dest]
                if not any(tuple(s) == dest for s in src):
                    loc.append(("gain", dest))
            for role, xy in loc:
                v = self.template(b, t, obj, role, xy, stride)
                parts = patch_parts(obj, xy, stride)
                if parts is None or v is None:
                    continue
                (ys, xs), (py, px), _ = parts
                field[i, :, ys, xs] += v[:, py, px]
                support[i, :, ys, xs] = True
            if random and field[i].any():
                rng = np.random.default_rng(
                    ed.seed("breakout-random", d["start"], j, obj, b, t)
                )
                count = int(support[i, 0].sum())
                field[i][:, support[i, 0]] = rng.standard_normal((ch, count)).astype(
                    "f"
                )
        delta = torch.from_numpy(field).to(DEVICE)
        mask = torch.from_numpy(support).to(DEVICE)
        norm = delta.flatten(1).norm(dim=1)
        local = (z * mask).flatten(1).norm(dim=1)
        ratio = local / z.flatten(1).norm(dim=1).clamp_min(1e-12)
        return delta * (local / norm.clamp_min(1e-10))[
            :, None, None, None
        ], torch.where(norm > 0, ratio, 0).cpu().numpy()

    def apply(self, ctx, a, xs, b, t, delta, gain):
        handle = getattr(self.net, b).register_forward_hook(
            lambda _m, _a, v: v + delta * gain
        )
        try:
            y = ed.euler(self.net, ctx, a, xs[t], t)
        finally:
            handle.remove()
        for u in range(t + 1, 3):
            y = ed.euler(self.net, ctx, a, y, u)
        return y


def paint(x, batch, obj, j, mode):
    """Edit only the target sprite on a copy. All other generated values stay float32."""
    out = x.clone()
    for i, (im, d) in enumerate(zip(pixels(x), batch)):
        o = observe(im)
        if obj == "brick":
            row, col = d["targets"][obj]
            out[i, :, 14 + row * 3 : 17 + row * 3, 8 * col : 8 * col + 8] = -1
            continue
        coords = target(d, obj, j)
        if mode == "newest":
            if obj == "paddle":
                old = target(d, obj, j, False)[0]
                coords = (
                    int(
                        np.clip(
                            target(d, obj, j - 1, False)[0] + coords[0] - old, 0, 136
                        )
                    ),
                    80,
                )
            else:
                coords = target(d, obj, j - 1)
        for box in o["balls"] if obj == "ball" else o["paddles"]:
            if obj == "paddle":
                x0, width = box
                y0 = 80
                height = 2
            else:
                x0, y0 = box
                width = height = 2
            # Below-wall cohorts: avoid erasing an occupied paddle/brick when a stray ball touches it.
            for yy in range(max(y0, 0), min(H, y0 + height)):
                for xx in range(max(0, x0), min(W, x0 + width)):
                    if obj == "ball" and (
                        (14 <= yy < 32 and o["wall"][(yy - 14) // 3, xx // 8])
                        or (
                            80 <= yy < 82
                            and any(p <= xx < p + ww for p, ww in o["paddles"])
                        )
                    ):
                        continue
                    out[i, :, yy, xx] = -1
        x0, y0 = coords
        ww = 16 if obj == "paddle" else 2
        if 0 <= y0 < H and x0 < W and x0 + ww > 0:
            color = torch.as_tensor(RED.copy(), device=DEVICE).float() / 127.5 - 1
            out[i, :, y0 : y0 + 2, max(0, x0) : min(x0 + ww, W)] = color[:, None, None]
    return out


def choose_sample(data, obj, n):
    pool = [d for d in data if obj in d["targets"]]
    return sorted(pool, key=lambda d: ed.seed("ss", obj, d["start"]))[:n]


def summarize(rows):
    return {
        k: float(np.mean([r[k] for r in rows]))
        for k in rows[0]
        if k not in ("start", "episode")
    }


def measures(batch, frames, obj, whole=None, local=0):
    result = []
    for i, (d, im) in enumerate(zip(batch, frames)):
        o = observe(im)
        sc = score(d, 7, o, obj)
        dest = target(d, obj, 7)
        if obj == "paddle":
            ex = len(o["paddles"]) == 1 and o["paddles"][0][0] == dest[0]
        elif obj == "ball":
            ex = len(o["balls"]) == 1 and tuple(o["balls"][0]) == dest
        else:
            ex = sc["hit"]
        result.append(
            dict(
                start=d["start"],
                episode=d["episode"],
                **sc,
                exact=bool(ex),
                local=float(local) if whole is not None and whole[i] > 0 else 0.0,
                whole=float(whole[i]) if whole is not None else 0.0,
            )
        )
    return result


@torch.inference_mode()
def sweep(obj, split, data, editor, selections):
    # Keep in-memory prefix and activation batches small on the M2. Save per-case hit bits for every dose.
    path = ROOT / f"single-{split}-{obj}.json"
    if path.exists():
        return read(path)
    data = choose_sample(data, obj, 24 if split == "val" else 32)
    rows = {}
    keys = ["raw", "pixel"]
    for b, t in SITES:
        keys.extend(f"{b}/{t + 1}/{s}" for s in DOSES)
        if split == "test":
            keys.append(f"{b}/{t + 1}/random")
    for k in keys:
        rows[k] = []
    for batch in chunks(data, 8):
        ctx = context(batch, 7)
        a = actions(batch, 7)
        z = draw(batch, 7)
        with capture(editor.net) as m:
            xs = ed.prefixes(editor.net, ctx, a, z)
        raw = pixels(xs[-1])
        obs = [observe(im) for im in raw]
        rows["raw"].extend(measures(batch, raw, obj))
        cp = ctx.clone()
        cp[:, -1] = paint(cp[:, -1], batch, obj, 7, "newest")
        rows["pixel"].extend(
            measures(batch, pixels(ed.prefixes(editor.net, cp, a, z)[-1]), obj)
        )
        for b, t in SITES:
            delta, ratio = editor.direction(m[b][t], batch, obs, obj, 7, b, t)
            for s in DOSES:
                ims = pixels(editor.apply(ctx, a, xs, b, t, delta, s))
                rows[f"{b}/{t + 1}/{s}"].extend(measures(batch, ims, obj, s * ratio, s))
            if split == "test":
                s = selections[f"{obj}/{b}/{t + 1}"]["dose"]
                delta, ratio = editor.direction(m[b][t], batch, obs, obj, 7, b, t, True)
                ims = pixels(editor.apply(ctx, a, xs, b, t, delta, s))
                rows[f"{b}/{t + 1}/random"].extend(
                    measures(batch, ims, obj, s * ratio, s)
                )
        print(split, obj, "scored batch", batch[0]["start"], flush=True)
    summary = {k: summarize(v) for k, v in rows.items()}
    # Store all binary case-level outcomes compactly, with a common case order.
    cols = (
        "hit",
        "exact",
        "legal",
        "protected",
        "rest",
        "duplicates",
        "board",
        "paddle",
        "ball",
    )
    np.savez_compressed(
        ROOT / f"single-{split}-{obj}-cases.npz",
        keys=list(rows),
        cols=cols,
        starts=[d["start"] for d in data],
        episodes=[d["episode"] for d in data],
        values=np.asarray(
            [[[r[c] for c in cols] for r in rr] for rr in rows.values()], np.uint8
        ),
    )
    output = {"starts": [d["start"] for d in data], "summary": summary}
    write_json(path, output)
    return output


def dose_choice(summary, b, t):
    vals = [(s, summary[f"{b}/{t + 1}/{s}"]) for s in DOSES]
    good = [v for v in vals if v[1]["hit"] >= 0.90]
    s, v = (
        good[0]
        if good
        else max(vals, key=lambda p: (p[1]["hit"], p[1]["protected"], -p[0]))
    )
    return dict(dose=s, cross=bool(good), **v)


def select_persistence(choices, obj):
    pool = [(b, choices[f"{obj}/{b}/1"]) for b in BLOCKS]
    if any(d["cross"] for b, d in pool):
        b, d = min(
            ((b, d) for b, d in pool if d["cross"]),
            key=lambda p: (p[1]["dose"], -p[1]["protected"], p[1]["whole"]),
        )
    else:
        b, d = max(pool, key=lambda p: (p[1]["hit"], p[1]["protected"], -p[1]["dose"]))
    return {"block": b, "step": 1, **d}


def run():
    freeze = EVIDENCE / "frozen-masks.json"
    assert read(freeze)["checkpoint"] == sha(CK)
    assert (EVIDENCE / "probes.json").is_file()
    edr = Editor()
    choices = {}
    for obj in OBJECTS:
        r = sweep(obj, "val", cases("val"), edr, {})
        for b, t in SITES:
            choices[f"{obj}/{b}/{t + 1}"] = dose_choice(r["summary"], b, t)
    selected = {obj: select_persistence(choices, obj) for obj in OBJECTS}
    write_json(
        EVIDENCE / "validation-selection.json",
        dict(freeze_sha256=sha(freeze), sites=choices, persistence=selected),
    )
    print("Locked validation choices", selected, flush=True)
    for obj in OBJECTS:
        r = sweep(obj, "test", cases("test"), edr, choices)
        for metric in ("hit", "dose"):
            vals = {}
            for b in BLOCKS:
                vals[b] = []
                for t in range(3):
                    if metric == "hit":
                        s = choices[f"{obj}/{b}/{t + 1}"]["dose"]
                        v = r["summary"][f"{b}/{t + 1}/{s}"]["hit"]
                    else:
                        dc = dose_choice(r["summary"], b, t)
                        v = dc["dose"] if dc["cross"] else None
                    vals[b].append(v)
            table_image(
                EVIDENCE / f"single-{obj}-{metric}.png",
                f"{obj} · held-out "
                + (
                    "hit at validation dose"
                    if metric == "hit"
                    else "minimum tested local norm at 90% hits"
                ),
                ["Step 1", "Step 2", "Step 3"],
                vals,
                limits=(0, 1 if metric == "hit" else 4),
            )
    write_json(
        ROOT / "single-done.json",
        {
            "mask_sha256": sha(freeze),
            "selection_sha256": sha(EVIDENCE / "validation-selection.json"),
        },
    )


if __name__ == "__main__":
    parser().parse_args()
    run()
