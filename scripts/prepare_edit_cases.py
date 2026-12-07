"""Choose legal edit targets from simulator state before running any model interventions."""

import argparse
import copy
import json
from pathlib import Path
import numpy as np
from neury.game import Snake, FOOD, BG
from neury.evaluation import grid
from neury.data import sha, write_json
from neury.editing import seed

TASKS = ("respawn", "head", "static")


def make(out, probes, root):
    if (out / "cases.json").exists():
        raise FileExistsError("choose a fresh output directory")
    rng = np.random.default_rng(82106)
    index = np.load(probes / "window-index.npz")
    chosen = {}
    wanted = {}
    for ti, task in enumerate(TASKS):
        for split in ("train", "val", "test"):
            ids = index[split + "_start"]
            mask = index[split + "_pickup_mask"] | index[split + "_respawn_mask"]
            live = ~index[split + "_terminal"]
            primary = "target" if task == "respawn" else "clean"
            groups = (
                [primary]
                if split != "test" or task == "respawn"
                else (
                    ["clean", "history", "target"]
                    if task == "head"
                    else ["clean", "history"]
                )
            )
            for group in groups:
                incl = {
                    "clean": mask == 0,
                    "history": (mask > 0) & (mask < 8),
                    "target": (mask & 8) != 0,
                }[group]
                pool = rng.permutation(ids[live & incl]).tolist()
                n = (
                    {
                        "train": (512 if ti == 0 else 256),
                        "val": 32,
                        "test": (128 if ti == 0 else 96),
                    }[split]
                    if group == primary
                    else 32
                )
                # All test respawns also form the preregistered first-step confirmation set.
                take = (
                    len(pool)
                    if (task, split) == ("respawn", "test")
                    else min(len(pool), n * (4 if task == "head" else 1))
                )
                key = (task, split, group)
                chosen[key] = (pool[:take], n)
                for k in pool[:take]:
                    wanted.setdefault(k, set()).add(key)
    m = json.loads((root / "manifest.json").read_text())
    g = Snake(m["board_size"], m["seed"])
    records = {}
    at = 0
    episode = 0
    for shard in m["shards"]:
        path = root / shard["name"]
        assert sha(path) == shard["sha256"]
        with np.load(path) as d:
            frames, actions, offsets = d["frames"], d["actions"], d["offsets"]
        for e, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
            assert np.array_equal(g.reset(), frames[lo])
            for j in range(lo, hi - 1):
                k = int(at + j - 3)
                a = int(actions[j - e])
                if j >= lo + 3 and k in wanted:
                    oldfood = g.food
                    factual = copy.deepcopy(g)
                    nxt, done = factual.step(a)
                    assert not done and np.array_equal(nxt, frames[j + 1])
                    board = grid(nxt, 8).ravel()
                    fhead = factual.body[0]
                    for key in wanted[k]:
                        task, split, group = key
                        rg = np.random.default_rng(seed(911, task, k))
                        ri = np.searchsorted(index[split + "_start"], k)
                        alt = -1
                        ref = board.copy()
                        if task == "head":
                            options = [
                                d
                                for d in range(4)
                                if d != (g.direction + 2) % 4
                                and g.next_cell(d) != fhead
                                and g.next_cell(d) != g.food
                                and g.safe(g.next_cell(d))
                            ]
                            if not options:
                                continue
                            alt = int(rg.choice(options))
                            cf = copy.deepcopy(g)
                            im, dead = cf.step(alt)
                            assert not dead
                            target = cf.body[0]
                            ref = grid(im, 8).ravel()
                        else:
                            free = (board == BG) | (board == FOOD)
                            if task == "static":
                                for im in frames[j - 3 : j + 1]:
                                    free &= grid(im, 8).ravel() == BG
                            legal = np.flatnonzero(free)
                            if not len(legal):
                                continue
                            target = divmod(int(rg.choice(legal)), 8)
                            ref[ref == FOOD] = BG
                            ref[8 * target[0] + target[1]] = FOOD
                        records[key, k] = dict(
                            task=task,
                            split=split,
                            group=group,
                            start=k,
                            episode=episode,
                            pickup_mask=int(index[split + "_pickup_mask"][ri]),
                            respawn_mask=int(index[split + "_respawn_mask"][ri]),
                            target=int(8 * target[0] + target[1]),
                            old_food=int(oldfood[0] * 8 + oldfood[1]),
                            action=a,
                            alt_action=alt,
                            ref="".join(map(str, ref)),
                            factual="".join(map(str, board)),
                        )
                im, done = g.step(a)
                assert np.array_equal(im, frames[j + 1])
            episode += 1
        at += len(frames)
    final = []
    for key, (ids, n) in chosen.items():
        eligible = [records[key, k] for k in ids if (key, k) in records]
        assert len(eligible) >= n, (key, len(eligible), n)
        keep = eligible if key[:2] == ("respawn", "test") else eligible[:n]
        for i, c in enumerate(keep):
            c["map"] = i < n
            final.append(c)
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "cases.json", final)
    print(
        [
            (key, len([c for c in final if (c["task"], c["split"], c["group"]) == key]))
            for key in chosen
        ],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/snake"))
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--respawn-retries", choices=[0], type=int, required=True)
    a = p.parse_args()
    make(a.out, a.probes, a.data)
