"""Score cached raw RGB with the corrected decoder and unchanged physical criteria."""

import argparse
import time
from pathlib import Path

import numpy as np

from neury.data import sha, write_json

from .audit_cases import DATA, EVIDENCE
from .checkpoint_check import clips, physical, rates, read, score
from .checkpoint_trend import BASE, OUT, PLAN, RENTAL, checkpoints
from .codec import rgb_decode

HORIZONS = (1, 4, 8, 16, 32)


def rollout_row(start, frames, rec):
    prev = rgb_decode(rec["frames"][3])
    valid = ball = paddle = bricks = True
    first_bad = None
    through = {}
    for h, img in enumerate(frames, 1):
        cur = rgb_decode(img)
        if valid and not physical(prev, cur):
            valid = False
            first_bad = h
        b, p, _, wall, _ = cur
        j = h + 3
        x, y = map(int, rec["ball"][j])
        ball &= b is not None and abs(b[0] - x) <= 2 and abs(b[1] - y) <= 1
        paddle &= p >= 0 and abs(p - int(rec["paddle"][j])) <= 2
        bricks &= np.array_equal(wall, rec["bricks"][j])
        if h in HORIZONS:
            through[str(h)] = {
                "valid": int(valid),
                "ball": int(ball),
                "paddle": int(paddle),
                "bricks": int(bricks),
                "all": int(ball and paddle and bricks),
            }
        prev = cur
    return {
        "start": start,
        "episode": rec["ep"],
        "first_invalid": first_bad,
        "through": through,
    }


def summarize_roll(rows):
    fields = ("valid", "ball", "paddle", "bricks", "all")
    return {
        str(h): {
            "n": len(rows),
            **{key: sum(r["through"][str(h)][key] for r in rows) for key in fields},
        }
        for h in HORIZONS
    }


def fixed_panel():
    plan = read(PLAN)
    samples = clips(DATA, plan)
    return plan, samples


def final_scores(plan, samples):
    baseline = read(BASE / "baseline.json")
    assert baseline["case_sha256"] == sha(PLAN)
    results = {}
    groups = {g: ids for g, ids in plan["cases"].items() if g != "rollout"}
    extra = plan["calibration_challenge"]
    assert sha(Path(extra["path"])) == extra["sha256"]
    with np.load(extra["path"]) as z:
        f, xy, px = z["frames"], z["ball_xy"], z["paddle_x"]
        wall = (
            np.unpackbits(z["bricks_packed"], axis=1, bitorder="little")[:, :108]
            .reshape(-1, 6, 18)
            .astype(bool)
        )
        groups["above_wall_calibration_only"] = []
        for j in extra["starts"]:
            k = 1_000_000_000 + j
            groups["above_wall_calibration_only"].append(k)
            samples[k] = {
                "frames": f[j : j + 5],
                "ball": xy[j : j + 5],
                "paddle": px[j : j + 5],
                "bricks": wall[j : j + 5],
            }
    for group, ids in groups.items():
        if not ids:
            results[group] = {
                arm: rates([]) for arm in ("model", "simulator", "copy_last")
            }
            continue
        with np.load(BASE / "predictions" / (group + ".npz")) as z:
            assert z["starts"].tolist() == ids
            results[group] = {
                "model": rates(
                    [score(im, samples[k], 4) for k, im in zip(ids, z["frames"])]
                ),
                "simulator": rates(
                    [score(samples[k]["frames"][4], samples[k], 4) for k in ids]
                ),
                "copy_last": rates(
                    [score(samples[k]["frames"][3], samples[k], 4) for k in ids]
                ),
            }
            if "shuffled_frames" in z:
                results[group]["action_shuffle"] = rates(
                    [
                        score(im, samples[k], 4)
                        for k, im in zip(ids, z["shuffled_frames"])
                    ]
                )
    sim, model = [], []
    for p in sorted((BASE / "predictions").glob("rollout-*.npz")):
        with np.load(p) as z:
            for k, frames in zip(z["starts"].tolist(), z["frames"]):
                rec = samples[k]
                sim.append(rollout_row(k, rec["frames"][4:36], rec))
                model.append(rollout_row(k, frames, rec))
    assert [r["start"] for r in model] == plan["cases"]["rollout"]
    old = {r["start"]: r for r in baseline["rollout_cases"]}
    changed = {}
    for rows, field in [(sim, "sim_valid"), (model, "valid")]:
        changed[field] = [
            {
                "start": r["start"],
                "old": old[r["start"]][field],
                "new": int(r["first_invalid"] is None),
            }
            for r in rows
            if (r["first_invalid"] is None) != old[r["start"]][field]
        ]
    subset = [m for m, s in zip(model, sim) if s["first_invalid"] is None]
    write_json(
        EVIDENCE / "corrected-baseline.json",
        {
            "checkpoint_sha256": baseline["checkpoint_sha256"],
            "case_sha256": sha(PLAN),
            "steps": 3,
            "retries": 0,
            **results,
            "model": summarize_roll(model),
            "simulator": summarize_roll(sim),
            "model_on_simulator_valid": summarize_roll(subset),
            "changed_rollouts": changed,
            "model_cases": model,
            "simulator_cases": sim,
        },
    )
    print(
        "Corrected 32-move scores",
        summarize_roll(sim)["32"],
        summarize_roll(model)["32"],
        "changed",
        changed,
        flush=True,
    )


def verify_audit(plan, samples):
    """Independently reproduce original clip outcomes and validate the RGB correction."""
    import hashlib
    import importlib.util
    import tarfile
    import tempfile
    from collections import Counter

    source = "dreamcade/games/breakout/codec.py"
    expected = read(RENTAL / "mac-evaluator.json")["files_sha256"][source]
    with tarfile.open(RENTAL / "mac-evaluator.tgz") as archive:
        raw = archive.extractfile(source).read()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("archived decoder differs from the original run")
    with tempfile.TemporaryDirectory() as temp:
        path = Path(temp) / "original_codec.py"
        path.write_bytes(raw)
        spec = importlib.util.spec_from_file_location("original_codec", path)
        original = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(original)

    historical = {r["start"]: r for r in read(BASE / "baseline.json")["rollout_cases"]}
    nclips = 0
    passes_on_reference_passing_moves = []
    for pred in sorted((BASE / "predictions").glob("rollout*.npz")):
        with np.load(pred) as z:
            for k, frames in zip(z["starts"].tolist(), z["frames"]):
                rec = samples[k]
                corrected = {}
                for stream, key in [
                    (frames, "valid"),
                    (rec["frames"][4:], "sim_valid"),
                ]:
                    ds = [original.rgb_decode(rec["frames"][3])] + [
                        original.rgb_decode(im) for im in stream
                    ]
                    assert all(physical(a, b) for a, b in zip(ds, ds[1:])) == bool(
                        historical[k][key]
                    )
                    ds = [rgb_decode(rec["frames"][3])] + [
                        rgb_decode(im) for im in stream
                    ]
                    corrected[key] = np.array(
                        [physical(a, b) for a, b in zip(ds, ds[1:])]
                    )
                if corrected["valid"][corrected["sim_valid"]].all():
                    passes_on_reference_passing_moves.append(k)
                nclips += 1
    val = set(read(EVIDENCE.parent / "episode-splits.json")["val"])
    count = Counter()
    for shard in read(DATA / "manifest.json")["shards"]:
        with np.load(DATA / shard["name"]) as z:
            ids = z["episode_ids"]
            if not any(i in val for i in ids):
                continue
            ims, xy = z["frames"], z["ball_xy"]
            for ep, lo, hi in zip(ids, z["offsets"][:-1], z["offsets"][1:]):
                if ep not in val:
                    continue
                for im, truth in zip(ims[lo:hi], xy[lo:hi]):
                    a, b = original.rgb_decode(im), rgb_decode(im)
                    count["frames"] += 1
                    if a[0] != b[0]:
                        assert a[0] and b[0] and a[0][1] == 31 and b[0][1] == 32
                        count["changes"] += 1
                        count["new_y_exact"] += int(b[0][1] == truth[1])
                        count["old_y_exact"] += int(a[0][1] == truth[1])
                        count["new_xy_exact"] += int(b[0][:2] == tuple(truth))
                    assert (
                        a[1:3] == b[1:3] and a[4] == b[4] and np.array_equal(a[3], b[3])
                    )
    ram_good = 0
    for k in plan["cases"]["rollout"]:
        rec = samples[k]
        ds = [
            (tuple(map(int, b)) if tuple(b) != (-1, -1) else None, int(p), None, w, 1)
            for b, p, w in zip(rec["ball"][3:], rec["paddle"][3:], rec["bricks"][3:])
        ]
        ram_good += int(all(physical(a, b) for a, b in zip(ds, ds[1:])))
    new = read(EVIDENCE / "corrected-baseline.json")
    static = [
        row
        for row in new["model_cases"]
        if (
            samples[row["start"]]["bricks"][3:] == samples[row["start"]]["bricks"][3]
        ).all()
    ]
    write_json(
        EVIDENCE / "decoder-verification.json",
        {
            "archived_decoder_sha256": expected,
            "corrected_decoder_sha256": sha(Path(source)),
            "legacy_pairs_reproduced": nclips,
            "full_validation": dict(count),
            "simulator_ram_valid_32": ram_good,
            "model_passes_on_reference_passing_moves": passes_on_reference_passing_moves,
            "static_reference_boards": {
                "n": len(static),
                "model_exact_through_32": sum(
                    r["through"]["32"]["bricks"] for r in static
                ),
            },
        },
    )


def score_trend(plan, samples, follow=False):
    selection = checkpoints()
    ordinary = plan["cases"]["ordinary"]
    rollout = plan["cases"]["rollout"]
    for entry in selection:
        folder = OUT / str(entry["update"])
        while not (folder / "done.json").exists():
            if not follow:
                raise FileNotFoundError(
                    f"Generate predictions for update {entry['update']} first"
                )
            time.sleep(5)
        identity = read(folder / "done.json")
        assert identity["checkpoint"] == entry["sha256"] and identity[
            "case_sha256"
        ] == sha(PLAN)
        one = np.load(folder / "ordinary.npy", mmap_mode="r")
        seq = np.load(folder / "rollout.npy", mmap_mode="r")
        if entry["update"] == selection[-1]["update"]:
            with np.load(BASE / "predictions/ordinary.npz") as f:
                np.testing.assert_array_equal(one[:, 0], f["frames"])
            for i in range(0, len(rollout), 8):
                with np.load(BASE / "predictions" / f"rollout-{i:04d}.npz") as f:
                    np.testing.assert_array_equal(seq[i : i + 8], f["frames"])
        ball = [score(im[0], samples[k], 4)["ball"] for k, im in zip(ordinary, one)]
        rows = [rollout_row(k, ims, samples[k]) for k, ims in zip(rollout, seq)]
        valid = [int(r["first_invalid"] is None) for r in rows]
        write_json(
            folder / "score.json", {**identity, "ball_hits": ball, "valid_32": valid}
        )
        print(entry["update"], sum(ball), sum(valid), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("final", "trend", "verify"))
    p.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    p.add_argument("--denoising-steps", type=int, choices=[3], required=True)
    p.add_argument(
        "--follow",
        action="store_true",
        help="wait for checkpoint_trend to produce each batch",
    )
    args = p.parse_args()
    plan, samples = fixed_panel()
    if args.mode == "final":
        final_scores(plan, samples)
    elif args.mode == "verify":
        verify_audit(plan, samples)
    else:
        score_trend(plan, samples, args.follow)
