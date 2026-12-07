"""Summarize paired outcomes, episode-bootstrap differences and raw triptychs."""

import csv
import gzip
import json
from collections import defaultdict

import numpy as np
from PIL import Image, ImageDraw

from neury import editing as ed
from neury.data import sha, write_json

from .study_cases import BLOCKS, DOSES, OBJECTS
from .study_common import EVIDENCE, HORIZONS, ROOT, cases, parser, read
from .study_persistence import ARMS
from .study_single import dose_choice


def csv_file(name, rows):
    with (EVIDENCE / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def pair(a, b, field="hit"):
    if not a:
        return dict(
            n=0, episodes=0, hits=0, control=0, delta_pp=None, low=None, high=None
        )
    assert [(r["start"], r["episode"]) for r in a] == [
        (r["start"], r["episode"]) for r in b
    ]
    x = np.asarray([int(r[field]) for r in a])
    y = np.asarray([int(r[field]) for r in b])
    ep, idx = np.unique([r["episode"] for r in a], return_inverse=True)
    w = np.random.default_rng(731).multinomial(
        len(ep), np.full(len(ep), 1 / len(ep)), size=2000
    )
    n = np.bincount(idx)
    v = np.bincount(idx, weights=x - y)
    lo, hi = np.percentile(100 * (w @ v) / (w @ n), [2.5, 97.5])
    return dict(
        n=len(x),
        episodes=len(ep),
        hits=int(x.sum()),
        control=int(y.sum()),
        delta_pp=float(100 * (x - y).mean()),
        low=float(lo),
        high=float(hi),
    )


def single_table():
    selection = read(EVIDENCE / "validation-selection.json")
    table = []
    curves = []
    for obj in OBJECTS:
        val = read(ROOT / f"single-val-{obj}.json")
        test = read(ROOT / f"single-test-{obj}.json")
        for split in ("val", "test"):
            source = ROOT / f"single-{split}-{obj}-cases.npz"
            (EVIDENCE / source.name).write_bytes(source.read_bytes())
        with np.load(ROOT / f"single-test-{obj}-cases.npz") as z:
            keys = z["keys"].tolist()
            cols = z["cols"].tolist()
            vals = z["values"]
            starts = z["starts"].tolist()
            eps = z["episodes"].tolist()

            def case(key):
                return [
                    dict(start=k, episode=e, **dict(zip(cols, row)))
                    for k, e, row in zip(starts, eps, vals[keys.index(key)])
                ]

            for b in BLOCKS:
                for t in range(3):
                    ch = selection["sites"][f"{obj}/{b}/{t + 1}"]
                    dose = ch["dose"]
                    emp = dose_choice(test["summary"], b, t)
                    k = f"{b}/{t + 1}/{dose}"
                    rs = case(k)
                    raw = case("raw")
                    rand = case(f"{b}/{t + 1}/random")
                    pix = case("pixel")
                    row = dict(
                        task=obj,
                        level=b,
                        step=t + 1,
                        n=len(rs),
                        val_n=len(val["starts"]),
                        dose=dose,
                        val_cross=ch["cross"],
                        val_hit=ch["hit"],
                        test_cross=test["summary"][k]["hit"] >= 0.9,
                        test_minimum=emp["dose"] if emp["cross"] else "",
                        **test["summary"][k],
                        raw=test["summary"]["raw"]["hit"],
                        random=test["summary"][f"{b}/{t + 1}/random"]["hit"],
                        pixel=test["summary"]["pixel"]["hit"],
                    )
                    for name, other in [("raw", raw), ("random", rand), ("pixel", pix)]:
                        st = pair(rs, other)
                        row.update(
                            {name + "_" + s: st[s] for s in ("delta_pp", "low", "high")}
                        )
                    row["new_collateral_vs_raw"] = sum(
                        v["protected"] and not x["protected"] for x, v in zip(rs, raw)
                    ) / len(rs)
                    table.append(row)
                    for s in DOSES:
                        key = f"{b}/{t + 1}/{s}"
                        curves.append(
                            dict(
                                task=obj,
                                level=b,
                                step=t + 1,
                                dose=s,
                                val_hit=val["summary"][key]["hit"],
                                test_hit=test["summary"][key]["hit"],
                                test_protected=test["summary"][key]["protected"],
                                test_whole=test["summary"][key]["whole"],
                                test_local=test["summary"][key]["local"],
                            )
                        )
    csv_file("single-step.csv", table)
    csv_file("dose-curves.csv", curves)
    return table


def gif(obj, arm, k, label, data, trace):
    leaf = ROOT / "persistence"
    files = sorted(leaf.glob(f"{obj}-[0-9][0-9]-{arm}.npz"))
    for f in files:
        with np.load(f) as z:
            ids = z["starts"].tolist()
            if k not in ids:
                continue
            edited = z["frames"][ids.index(k)]
            break
    else:
        raise ValueError(k)
    with np.load(ROOT / "raw" / f"{k}.npz") as z:
        raw = z["frames"]
    ref = data[k][obj + "_frames"]
    images = []
    for i, im in enumerate(edited):
        if i < 2:
            continue
        w, h = 288, 176
        panel = Image.new("RGB", (w * 3, h + 36), "#1b2029")
        d = ImageDraw.Draw(panel)
        for j, (title, frame) in enumerate(
            zip(("Unedited", arm, "Counterfactual ALE"), (raw[i], im, ref[i + 4]))
        ):
            d.text((j * w + 5, 3), f"{title}    {obj} {i - 3:+d}", fill="white")
            panel.paste(
                Image.fromarray(frame).resize((w, h), Image.Resampling.NEAREST),
                (j * w, 18),
            )
        d.text(
            (5, h + 19),
            f"case {k}   target {trace[i]['target_xy']}   model paddles {trace[i]['paddles']}   balls {trace[i]['balls']}",
            fill="white",
        )
        images.append(panel)
    path = EVIDENCE / f"{obj}-{label}-{k}.gif"
    images[0].save(
        path, save_all=True, append_images=images[1:], duration=150, loop=0, disposal=2
    )
    return path.name


def summarize():
    single_table()
    masks = read(EVIDENCE / "frozen-masks.json")
    frozen = {r["start"]: r for r in masks["rows"]}
    sel = read(EVIDENCE / "validation-selection.json")
    assert sel["freeze_sha256"] == sha(EVIDENCE / "frozen-masks.json")
    groups = defaultdict(list)
    traces = {}
    data = {d["start"]: d for d in cases("test")}
    for file in sorted((ROOT / "persistence").glob("*.json")):
        q = read(file)
        for r in q["rows"]:
            groups[r["task"], r["arm"], r["h"]].append(r)
        for tr in q["traces"]:
            traces[tr["task"], tr["arm"], tr["start"]] = tr
    for rows in groups.values():
        rows.sort(key=lambda r: r["start"])

    def dump(name, records):
        with gzip.open(EVIDENCE / name, "wt", encoding="utf-8") as f:
            for row in records:
                f.write(json.dumps(row, separators=(",", ":")) + "\n")

    dump("paired-cases.jsonl.gz", (r for rr in groups.values() for r in rr))
    dump("object-traces.jsonl.gz", traces.values())
    refs = {
        (r["start"], r["task"], r["h"]): r
        for r in read(EVIDENCE / "reference-observability.json")
    }
    coverage = []
    summary = []
    for obj in OBJECTS:
        for h in HORIZONS:
            if obj == "ball" and h > 8:
                continue
            raw = groups[obj, "raw", h]
            n = len(raw)
            assert n == sum(obj in d["targets"] for d in data.values())
            cov = dict(
                task=obj,
                h=h,
                legal=n,
                tracked=sum(r["tracked"] for r in raw),
                reference_ok=sum(r["reference_ok"] for r in raw),
                contact=sum(r["contact"] for r in raw),
                eligible=sum(r["use"] for r in raw),
                above=sum(r["ref_above"] for r in raw),
                life_loss=sum(r["ref_loss"] for r in raw),
                relaunch=sum(r["ref_relaunch"] for r in raw),
                terminal=sum(r["ref_terminal"] for r in raw),
            )
            coverage.append(cov)
            for arm in ARMS[obj]:
                rows = groups[obj, arm, h]
                assert all(
                    (a["start"], a["tracked"], a["use"])
                    == (b["start"], b["tracked"], b["use"])
                    for a, b in zip(rows, raw)
                )
                selections = {
                    "paired": [r["use"] for r in raw],
                    "all_started": [True] * n,
                    "factual_tracked": [r["tracked"] for r in raw],
                    "ref_observable": [
                        r["reference_ok"] and not r["contact"] for r in raw
                    ],
                    "distinct": [r["use"] and r["distinct"] for r in raw],
                    "life_loss": [r["ref_loss"] for r in raw],
                    "relaunch": [r["ref_relaunch"] for r in raw],
                    "above_wall": [r["ref_above"] for r in raw],
                    "terminal": [r["ref_terminal"] for r in raw],
                }
                selections["paired_rgb_observable"] = [
                    r["use"] and refs[r["start"], obj, h]["target_rgb_through"]
                    for r in raw
                ]
                if obj == "ball":
                    selections.update(
                        common8=[
                            frozen[r["start"]]["masks"]["ball"]["8"]["use"] for r in raw
                        ],
                        bounce=[r["use"] and r["bounce"] for r in raw],
                        brick_hit=[r["use"] and r["brick_hit"] for r in raw],
                    )
                for name, mask in selections.items():
                    a = [v for v, m in zip(rows, mask) if m]
                    b = [v for v, m in zip(raw, mask) if m]
                    row = dict(
                        task=obj, h=h, arm=arm, population=name, legal=n, **pair(a, b)
                    )
                    for field in (
                        "through",
                        "installed",
                        "ball",
                        "paddle",
                        "board",
                        "rest",
                        "protected",
                        "vel",
                        "joint",
                        "snap",
                        "ever_snap",
                        "third",
                        "unresolved",
                        "ever_duplicate",
                        "dual_position",
                        "full_dual",
                        "mirror",
                        "missing",
                        "model_dropout",
                    ):
                        row[field] = sum(v[field] for v in a)
                    summary.append(row)
    csv_file("coverage.csv", coverage)
    csv_file("persistence.csv", summary)
    contrasts = []
    for obj, first, second in [
        ("paddle", "internal-1-corrected", "internal-1"),
        ("paddle", "pixel-1-corrected", "pixel-1"),
        ("brick", "internal-2", "internal-1"),
        ("brick", "internal-3", "internal-1"),
        ("brick", "internal-4", "internal-1"),
        ("ball", "internal-2", "internal-1"),
        ("ball", "pixel-2", "pixel-1"),
        ("ball", "pixel-2", "pixel-2-paused"),
    ]:
        for h in HORIZONS:
            if obj == "ball" and h > 8:
                continue
            aa = groups[obj, first, h]
            bb = groups[obj, second, h]
            for pop in ("paired", "distinct", "all_started"):
                ri = [
                    i
                    for i, r in enumerate(aa)
                    if pop == "all_started"
                    or (r["use"] and (pop != "distinct" or r["distinct"]))
                ]
                for field in (
                    "hit",
                    "through",
                    "vel",
                    "joint",
                    "ever_duplicate",
                    "dual_position",
                ):
                    contrasts.append(
                        dict(
                            task=obj,
                            h=h,
                            arm=first,
                            control_arm=second,
                            population=pop,
                            metric=field,
                            **pair([aa[i] for i in ri], [bb[i] for i in ri], field),
                        )
                    )
    csv_file("arm-contrasts.csv", contrasts)
    media = {}
    for obj in OBJECTS:
        last = 8 if obj == "ball" else 32
        pool = [
            r["start"]
            for r in groups[obj, "raw", last]
            if r["use"] and (obj != "paddle" or r["distinct"])
        ]
        k = min(pool, key=lambda x: ed.seed("example", obj, x))
        for arm in (
            ["internal-1", "internal-1-corrected"]
            if obj == "paddle"
            else ["internal-1", "internal-4" if obj == "brick" else "internal-2"]
        ):
            media[obj + "/" + arm] = gif(
                obj, arm, k, arm, data, traces[obj, arm, k]["moves"]
            )
    candidates = [r for r in groups["paddle", "internal-1", 4] if r["ever_duplicate"]]
    if not candidates:
        candidates = [
            r for r in groups["paddle", "internal-1", 32] if r["ever_duplicate"]
        ]
    if candidates:
        ex = sorted(
            candidates, key=lambda r: (not r["dual_position"], not r["use"], r["start"])
        )[0]["start"]
        for arm in ("internal-1", "internal-1-corrected"):
            media["double/" + arm] = gif(
                "paddle",
                arm,
                ex,
                "duplicate-" + arm,
                data,
                traces["paddle", arm, ex]["moves"],
            )
    doubles = []
    for (obj, arm, k), tr in traces.items():
        if obj == "paddle":
            for q in tr["moves"]:
                if q["duplicate"]:
                    doubles.append(
                        dict(
                            start=k,
                            episode=tr["episode"],
                            arm=arm,
                            move=q["move"],
                            components=q["paddle_runs"],
                            correct_and_factual=q["dual_position"],
                            matched_full_widths=q["full_dual"],
                            mirror_about_previous_factual=q["mirror"],
                        )
                    )
    history_window = []
    for arm in ARMS["paddle"]:
        paddle_traces = [
            v for (obj, a, _), v in traces.items() if obj == "paddle" and a == arm
        ]
        for h in range(33):
            rr = [tr["moves"][h + 3] for tr in paddle_traces]
            history_window.append(
                dict(
                    arm=arm,
                    free_move=h,
                    n=len(rr),
                    hits=sum(x["hit"] for x in rr),
                    distinct=sum(x["distinct"] for x in rr),
                    multiple=sum(x["duplicate"] for x in rr),
                    both_positions=sum(x["dual_position"] for x in rr),
                    both_full_width=sum(x["full_dual"] for x in rr),
                    mirror=sum(x["mirror"] for x in rr),
                )
            )
    csv_file("paddle-history-window.csv", history_window)
    write_json(EVIDENCE / "paddle-multiple-components.json", doubles)
    if not candidates:
        seen = [
            r for r in doubles if r["move"] >= 0 and r["arm"].startswith("internal")
        ]
        if seen:
            ex = sorted(
                seen,
                key=lambda r: (
                    not r["matched_full_widths"],
                    not r["correct_and_factual"],
                    r["start"],
                ),
            )[0]
            k, arm = ex["start"], ex["arm"]
            media["double/" + arm] = gif(
                "paddle",
                arm,
                k,
                "duplicate-" + arm,
                data,
                traces["paddle", arm, k]["moves"],
            )
    write_json(EVIDENCE / "media.json", media)
    print("Report tables and triptychs ready", flush=True)


if __name__ == "__main__":
    parser().parse_args()
    summarize()
