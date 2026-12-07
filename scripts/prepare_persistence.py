"""Reconstruct paired simulator branches and recorded action tapes on held-out edit windows."""

import argparse, copy, csv, json
from pathlib import Path
import numpy as np
from neury.data import sha, write_json
from neury.evaluation import grid
from neury.game import Snake

T = 36


def pos(v):
    return -1 if v is None else 8 * v[0] + v[1]


def record(g):
    return grid(g.render(), 8).ravel(), int(g.done), pos(g.body[0]), pos(g.food)


def branches(g, c, actions, raw_food):
    orig, cf = copy.deepcopy(g), copy.deepcopy(g)
    tag = c["task"]
    dst = divmod(c["target"], 8)
    if tag == "static":
        cf.food = dst
    orig.step(actions[0])
    cf.step(c["alt_action"] if tag == "head" else actions[0])
    assert "".join(map(str, grid(orig.render(), 8).ravel())) == c["factual"]
    if tag == "respawn":
        cf.food = dst
        if raw_food >= 0:
            orig.food = divmod(raw_food, 8)
    assert "".join(map(str, grid(cf.render(), 8).ravel())) == c["ref"]
    rows = []
    for t in range(T):
        if t:
            for x in (orig, cf):
                if not x.done:
                    x.step(actions[t])
        rows.append((*record(orig), *record(cf)))
    return tuple(np.array(q) for q in zip(*rows))


def main(a):
    root = Path(a.data)
    m = json.loads((root / "manifest.json").read_text())
    items = [
        v
        for v in json.loads((a.edits / "cases.json").read_text())
        if v["split"] == "test"
    ]
    ends = []
    at = 0
    for s in m["shards"]:
        with np.load(root / s["name"]) as d:
            o = d["offsets"] + at
        ends.extend(map(int, o[1:]))
        at += s["frames"]
    wanted = {}
    for c in items:
        if c["start"] + 3 + T < ends[c["episode"]]:
            wanted.setdefault(c["start"], []).append(c)
    with (a.baseline / "food-windows.csv").open() as f:
        food = {int(r["window_start"]): r for r in csv.DictReader(f)}
    sim = Snake(8, m["seed"])
    at = 0
    accepted = {}
    for s in m["shards"]:
        path = root / s["name"]
        assert sha(path) == s["sha256"]
        with np.load(path) as d:
            frames, acts, off = d["frames"], d["actions"], d["offsets"]
        for e, (lo, hi) in enumerate(zip(off[:-1], off[1:])):
            assert np.array_equal(sim.reset(), frames[lo])
            for j in range(lo, hi - 1):
                k = int(at + j - 3)
                if j >= lo + 3 and k in wanted:
                    tape = acts[j - e : j - e + T].astype(int)
                    assert len(tape) == T
                    for c in wanted[k]:
                        old = food[k]
                        valid = bool(int(old["legal_food_on_target_board"]))
                        raw_pos = (
                            8 * int(old["predicted_row"]) + int(old["predicted_col"])
                            if valid
                            else -1
                        )
                        b = branches(sim, c, tape, raw_pos)
                        _, ft, fh, ff, _, ct, ch, cf = b
                        # The prescribed target must be live and interpretable through four warm-up moves.
                        # No filtered test prefix depends on an edited model prediction.
                        if ct[:4].any():
                            continue
                        if c["task"] == "head" and (
                            ft[:4].any() or np.any(ch[:4] == fh[:4])
                        ):
                            continue
                        if c["task"] != "head" and np.any(cf[:4] != c["target"]):
                            continue
                        accepted[c["task"], k] = (b, tape, raw_pos)
                im, _ = sim.step(int(acts[j - e]))
                assert np.array_equal(im, frames[j + 1])
        at += s["frames"]
    chosen = []
    arrays = {
        k: []
        for k in (
            "fboard",
            "fterm",
            "fhead",
            "ffood",
            "cboard",
            "cterm",
            "chead",
            "cfood",
            "actions",
            "eligible_anchor",
        )
    }
    counts = {}
    for task in ("respawn", "head", "static"):
        for group in ("target", "clean", "history"):
            subset = [c for c in items if (c["task"], c["group"]) == (task, group)]
            if not subset:
                continue
            valid = [c for c in subset if (task, c["start"]) in accepted]
            eps = set()
            picked = []
            cap = 64 if task == "respawn" else 48 if group == "clean" else 20
            for c in valid:
                if c["episode"] in eps or len(picked) >= cap:
                    continue
                picked.append(c)
                eps.add(c["episode"])
            counts[task + "/" + group] = [
                len(subset),
                sum(c["start"] + 3 + T < ends[c["episode"]] for c in subset),
                len(valid),
                len(picked),
            ]
            for c in picked:
                b, tape, raw_pos = accepted[task, c["start"]]
                chosen.append(c)
                for key, v in zip(arrays, b):
                    arrays[key].append(v)
                arrays["actions"].append(tape)
                arrays["eligible_anchor"].append(
                    task != "respawn" or (raw_pos >= 0 and raw_pos != c["target"])
                )
    a.results.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(
        a.results / "references.npz", **{k: np.stack(v) for k, v in arrays.items()}
    )
    write_json(
        a.results / "cohorts.json",
        dict(
            cases=chosen,
            counts=counts,
            columns=[
                "single_step",
                "recorded_tape",
                "eligible_induction",
                "selected_distinct_episodes",
            ],
        ),
    )
    print(counts, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", default="data/snake")
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--edits", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--respawn-retries", type=int, required=True, choices=[0])
    p.add_argument("--denoising-steps", type=int, required=True, choices=[3])
    main(p.parse_args())
