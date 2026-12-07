"""Release matched installed contexts into the raw model on frozen factual masks."""

import numpy as np
import torch

from neury import editing as ed
from neury.data import sha, write_json
from neury.model import append_frame, pixels

from .study_cases import OBJECTS
from .study_common import (
    DEVICE,
    EVIDENCE,
    ROOT,
    actions,
    cases,
    chunks,
    context,
    draw,
    observe,
    parser,
    read,
    score,
    target,
)
from .study_single import Editor, paint

ARMS = {
    "paddle": [
        "raw",
        "raw-corrected",
        "internal-1",
        "internal-1-corrected",
        "random-1",
        "pixel-1",
        "pixel-1-corrected",
    ],
    "brick": [
        "raw",
        "internal-1",
        "internal-2",
        "internal-3",
        "internal-4",
        "random-1",
        "pixel-1",
        "pixel-2",
        "pixel-3",
        "pixel-4",
    ],
    "ball": [
        "raw",
        "internal-1",
        "internal-2",
        "random-1",
        "pixel-1",
        "pixel-2",
        "pixel-2-paused",
    ],
}


def raw_data(batch, frozen):
    histories = []
    images = []
    for d in batch:
        path = ROOT / "raw" / f"{d['start']}.npz"
        assert sha(path) == frozen[d["start"]]["raw_sha256"]
        with np.load(path) as f:
            histories.append(f["installation"])
            images.append(f["frames"])
    return torch.as_tensor(np.stack(histories), device=DEVICE), np.stack(images)


def frames_for_arm(edr, batch, obj, arm, choice, history, raw, cache):
    end = 16 if obj == "ball" else 40
    if arm == "raw":
        return raw[:, : end - 4], np.zeros((len(batch), 4))
    base = arm.replace("-corrected", "")
    corrected = arm.endswith("-corrected")
    if base not in cache:
        ctx = context(batch, 4)
        ims = []
        norms = np.zeros((len(batch), 4))
        count = 0 if base == "raw" else int(base.split("-")[1])
        for j in range(4, 8):
            if j < 8 - count:
                y = history[:, j - 4]
            else:
                a = actions(batch, j)
                z = draw(batch, j)
                if base.startswith("pixel"):
                    raw_y = ed.prefixes(edr.net, ctx, a, z)[-1]
                    y = paint(
                        raw_y,
                        batch,
                        obj,
                        7 if base.endswith("paused") else j,
                        "install",
                    )
                else:
                    b = choice["block"]
                    t = choice["step"] - 1
                    store = []
                    hook = getattr(edr.net, b).register_forward_hook(
                        lambda mod, args, v: store.append(v)
                    )
                    try:
                        xs = ed.prefixes(edr.net, ctx, a, z)
                    finally:
                        hook.remove()
                    observ = [observe(im) for im in pixels(xs[-1])]
                    delta, ratio = edr.direction(
                        store[t], batch, observ, obj, j, b, t, base.startswith("random")
                    )
                    y = edr.apply(ctx, a, xs, b, t, delta, choice["dose"])
                    norms[:, j - 4] = ratio * choice["dose"]
            ctx = append_frame(ctx, y)
            ims.append(pixels(y))
        cache[base] = (ctx, np.stack(ims, axis=1), norms)
    ctx, installed, norms = cache[base]
    ims = []
    for j in range(8, end):
        y = ed.prefixes(edr.net, ctx, actions(batch, j, corrected), draw(batch, j))[-1]
        ctx = append_frame(ctx, y)
        ims.append(pixels(y))
    return np.concatenate([installed, np.stack(ims, axis=1)], axis=1), norms


def per_case(d, obj, arm, ims, norms, mask):
    xy, px, wall = d[obj + "_labels"]
    fxy, fp, fw = d["labels"]
    oh = [observe(im) for im in ims]
    scores = [score(d, j, o, obj) for j, o in enumerate(oh, 4)]
    old = [score(d, j, o, obj, False) for j, o in enumerate(oh, 4)]

    def distinct(j):
        if obj == "brick":
            r, c = d["targets"]["brick"]
            return bool(wall[j, r, c] != fw[j, r, c])
        if obj == "paddle":
            return abs(int(px[j]) - int(fp[j])) > 4
        return bool(np.any(np.abs(xy[j] - fxy[j]) > np.array([4, 2])))

    rows = []
    trace = []
    for i, (o, s, f) in enumerate(zip(oh, scores, old)):
        j = i + 4
        dupl = len(o["paddles"]) > 1
        loc = [p[0] for p in o["paddles"]]
        mirror = 2 * int(fp[j - 1]) - int(px[j])
        two = bool(
            dupl
            and distinct(j)
            and any(abs(v - int(px[j])) <= 2 for v in loc)
            and any(abs(v - int(fp[j])) <= 2 for v in loc)
        )
        mirrored = bool(
            dupl
            and abs(mirror - int(px[j])) > 4
            and any(abs(v - int(px[j])) <= 2 for v in loc)
            and any(abs(v - mirror) <= 2 for v in loc)
        )
        full_two = False
        if obj == "paddle" and two:
            factual = observe(d["frames"][j])["paddles"]
            alternate = observe(d["paddle_frames"][j])["paddles"]
            if len(factual) == len(alternate) == 1:
                full_two = all(
                    any(abs(x - rx) <= 2 and abs(w - rw) <= 2 for x, w in o["paddles"])
                    for rx, rw in (factual[0], alternate[0])
                )
        velocity = False
        if (
            i
            and (xy[j : j + 1, 1] >= 0).all()
            and xy[j - 1, 1] >= 0
            and len(o["balls"]) == len(oh[i - 1]["balls"]) == 1
        ):
            dv = np.array(o["balls"][0]) - np.array(oh[i - 1]["balls"][0])
            velocity = bool((np.abs(dv - (xy[j] - xy[j - 1])) <= [2, 1]).all())
        trace.append(
            dict(
                move=j - 7,
                hit=s["hit"],
                factual=f["hit"],
                distinct=distinct(j),
                duplicate=dupl,
                dual_position=two,
                full_dual=full_two,
                mirror=mirrored,
                ball_count=len(o["balls"]),
                paddle_count=len(loc),
                velocity=velocity,
                paddles=loc,
                paddle_runs=o["paddles"],
                balls=o["balls"],
                target_xy=target(d, obj, j),
                factual_xy=target(d, obj, j, False),
            )
        )
    for h, m in mask.items():
        h = int(h)
        i = 3 + h
        s = scores[i]
        tr = trace[i]
        seq = trace[4 : i + 1]
        dif = np.diff(xy[6 : 8 + h].astype(int), axis=0)
        bounce = bool((dif[1:] * dif[:-1] < 0).any())
        row = dict(
            start=d["start"],
            episode=d["episode"],
            task=obj,
            arm=arm,
            h=h,
            **m,
            **s,
            installed=scores[3]["hit"],
            through=all(v["hit"] for v in scores[3 : i + 1]),
            distinct=tr["distinct"],
            snap=bool(tr["distinct"] and tr["factual"] and not tr["hit"]),
            third=bool(
                tr["distinct"]
                and not tr["factual"]
                and not tr["hit"]
                and (
                    obj == "brick"
                    or (tr["paddle_count"] if obj == "paddle" else tr["ball_count"])
                    == 1
                )
            ),
            unresolved=bool(
                (obj == "paddle" and tr["paddle_count"] != 1)
                or (obj == "ball" and tr["ball_count"] != 1)
            ),
            ever_snap=bool(
                scores[3]["hit"]
                and any(v["distinct"] and v["factual"] and not v["hit"] for v in seq)
            ),
            vel=tr["velocity"],
            joint=bool(tr["velocity"] and tr["hit"]),
            bounce=bounce,
            brick_hit=bool((wall[7 : i + 5] != wall[7]).any()),
            ever_duplicate=any(v["duplicate"] for v in seq),
            dual_position=any(v["dual_position"] for v in seq),
            full_dual=any(v["full_dual"] for v in seq),
            mirror=any(v["mirror"] for v in seq),
            missing=any(v["ball_count"] == 0 for v in seq),
            model_dropout=any(
                a["ball_count"] == b["ball_count"] == 0 for a, b in zip(seq, seq[1:])
            ),
            ref_loss=bool(d[obj + "_events"][8 : 8 + h, 0].any()),
            ref_launch=bool(d[obj + "_events"][8 : 8 + h, 1].any()),
            ref_relaunch=bool(d[obj + "_events"][8 : 8 + h, 1].any()),
            ref_terminal=bool(d[obj + "_events"][8 : 8 + h, 2].any()),
            ref_above=bool(((xy[8 : 8 + h, 1] >= 0) & (xy[8 : 8 + h, 1] < 14)).any()),
        )
        rows.append(row)
    return rows, dict(
        start=d["start"],
        episode=d["episode"],
        task=obj,
        arm=arm,
        installation_whole_norm=norms.tolist(),
        moves=trace,
    )


@torch.inference_mode()
def run():
    maskfile = EVIDENCE / "frozen-masks.json"
    frozen = {r["start"]: r for r in read(maskfile)["rows"]}
    selections = read(EVIDENCE / "validation-selection.json")
    assert selections["freeze_sha256"] == sha(maskfile)
    edr = Editor()
    items = cases("test")
    leaf = ROOT / "persistence"
    leaf.mkdir(exist_ok=True)
    for obj in OBJECTS:
        data = [d for d in items if obj in d["targets"]]
        for bi, batch in enumerate(chunks(data, 8)):
            file = leaf / f"{obj}-{bi:02d}.json"
            if file.exists():
                continue
            rawctx, raw = raw_data(batch, frozen)
            cache = {}
            rows = []
            traces = []
            for j in range(4, 40):
                import hashlib

                for d, v in zip(batch, draw(batch, j).cpu().numpy()):
                    assert (
                        hashlib.sha256(v.tobytes()).hexdigest()
                        == frozen[d["start"]]["noise_sha256"][j - 4]
                    )
            for arm in ARMS[obj]:
                ims, norms = frames_for_arm(
                    edr,
                    batch,
                    obj,
                    arm,
                    selections["persistence"][obj],
                    rawctx,
                    raw,
                    cache,
                )
                for d, im, norm in zip(batch, ims, norms):
                    rr, trace = per_case(
                        d, obj, arm, im, norm, frozen[d["start"]]["masks"][obj]
                    )
                    rows += rr
                    traces.append(trace)
                np.savez_compressed(
                    leaf / f"{obj}-{bi:02d}-{arm}.npz",
                    starts=[d["start"] for d in batch],
                    frames=ims,
                )
            write_json(file, {"rows": rows, "traces": traces})
            print("persist", obj, bi, "/", (len(data) + 7) // 8, flush=True)
    write_json(
        ROOT / "persistence-done.json",
        {
            "frozen": sha(maskfile),
            "selection": sha(EVIDENCE / "validation-selection.json"),
        },
    )


if __name__ == "__main__":
    parser().parse_args()
    run()
