"""Build paired, replay-verified ALE branches for the local Breakout edit study."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from neury.data import sha, write_json
from neury.editing import seed
from .checkpoint_check import read
from .codec import ADDR, BIT, crop, ram_labels, rgb_decode
from .collect import Game
from .protocol import ordinary

ROOT = Path("runs/breakout-edits")
DATA = Path("data/breakout")
PLAN = Path("runs/breakout-final-plan")
CK = Path("runs/downloads/breakout-main/latest.pt")
EVIDENCE = Path(__file__).parent / "evidence" / "editing"
OBJECTS = ("paddle", "brick", "ball")
HORIZONS = (1, 4, 8, 16, 32)
BLOCKS = ("enc", "b0", "d1", "b1", "d2", "mid", "u1", "u0")
DOSES = (0.025, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def choose(index):
    # Global start points to the first of the four seed frames. Release is start+7.
    clean = ordinary(index)
    es = index["episode_step"]
    rng = np.random.default_rng(730)
    out = {}
    for split, name, n in [(0, "train", 384), (1, "val", 96)]:
        ok = (index["split"] == split) & clean & (es >= 3)
        for shift in (1, 2, 3):
            ok &= np.roll(clean, shift)
        pool = index["start"][ok] - 3
        out[name] = sorted(rng.choice(pool, n, replace=False).tolist())
    out["test"] = [k - 4 for k in read(PLAN / "cases.json")["cases"]["rollout"]]
    # Simulator-state diagnostics are kept out of ordinary fitting and site selection.
    event_pool = (
        index["start"][
            (index["split"] == 2)
            & (index["episode_step"] >= 3)
            & ((index["life_loss_mask"] != 0) | (index["launch_mask"] != 0))
        ]
        - 3
    )
    out["events"] = sorted(
        rng.choice(np.setdiff1d(event_pool, out["test"]), 32, replace=False).tolist()
    )
    return out


def move(ale, a, brick=None, contacts=None):
    life = ale.lives()
    last = int(ale.getRAM()[101])
    launch = False
    for _ in range(4):
        ale.act(ale.getMinimalActionSet()[int(a)])
        ram = ale.getRAM()
        y = int(ram[101])
        if brick is not None and y:
            row, col = brick
            bx = int(ram[99]) - 57
            by = y + 9
            if (
                bx < 8 * col + 8
                and bx + 2 > 8 * col
                and by < 57 + 6 * row + 6
                and by + 4 > 57 + 6 * row
            ):
                contacts[-1] = True
        launch |= last == 0 and 0 < y <= 185
        last = y
        if ale.game_over():
            break
    return (
        crop(ale.getScreenRGB()),
        ale.getRAM().copy(),
        (ale.lives() < life, launch, ale.game_over()),
    )


def branch(
    ale, state, actions, frames, ram, task, start, wall_choice=None, train=False
):
    """Change a paddle command, an exposed two-bit brick, or a live ball trajectory."""
    fact_xy, fact_px, fact_wall = ram_labels(ram)
    rng = np.random.default_rng(seed("breakout-branch", task, start))
    if task == "paddle":
        options = list(rng.permutation([2, 3]))
    elif task == "brick":
        r, c = wall_choice
        options = [(r, c)] if r >= 0 else []
    else:
        options = list(rng.permutation([-40, 40, -24, 24]))
    for option in options:
        ale.restoreSystemState(state)
        tape = actions.copy()
        if task == "paddle":
            tape[6] = int(option)
            if train and start % 3 != 0:
                delta = 24 if option == 2 else -24
                ale.setRAM(72, int(np.clip(int(ram[0, 72]) + delta, 55, 191)))
        elif task == "brick":
            r, c = option
            address = int(ADDR[r, c])
            before = int(ram[0, address])
            ale.setRAM(address, before & ~(3 << int(BIT[c])))
        else:
            if int(ram[0, 105]) == 0 or not 3 <= int(fact_xy[0, 0]) + option <= 138:
                continue
            ale.setRAM(99, int(ram[0, 99]) + int(option))
            # Reflect the 8.8 horizontal speed. Vertical velocity and phase stay fixed.
            speed = -((int(ram[0, 105]) << 8) + int(ram[0, 104])) % 65536
            ale.setRAM(105, speed >> 8)
            ale.setRAM(104, speed & 255)
        ims = [frames[0]]
        rr = [ale.getRAM().copy()]
        events = [(False, False, False)]
        contacts = [False]
        for a in tape:
            contacts.append(False)
            if ale.game_over():
                ims.append(ims[-1])
                rr.append(rr[-1])
                events.append((False, False, True))
            else:
                im, r0, ev = move(
                    ale, a, wall_choice if task == "brick" else None, contacts
                )
                ims.append(im)
                rr.append(r0)
                events.append(ev)
        ims, rr, events = np.array(ims), np.array(rr), np.array(events)
        xy, px, wall = ram_labels(rr)
        if events[1:8].any() or (xy[1:8, 1] < 32).any():
            continue
        if task == "paddle":
            if (
                abs(int(px[7]) - int(fact_px[7])) < 8
                or not np.array_equal(xy[7], fact_xy[7])
                or not np.array_equal(wall[7], fact_wall[7])
            ):
                continue
            _, decoded, width, _, _ = rgb_decode(ims[7])
            if abs(decoded - px[7]) > 2 or decoded < 0:
                continue
        elif task == "brick":
            diff = wall[1:8] != fact_wall[1:8]
            if (
                not (diff.sum((1, 2)) == 1).all()
                or not diff[:, r, c].all()
                or not np.array_equal(xy[1:8], fact_xy[1:8])
                or not np.array_equal(px[1:8], fact_px[1:8])
            ):
                continue
            if any(
                not np.array_equal(rgb_decode(im)[3], w)
                for im, w in zip(ims[1:8], wall[1:8])
            ):
                continue
        else:
            if not np.array_equal(px[1:8], fact_px[1:8]) or not np.array_equal(
                wall[1:8], fact_wall[1:8]
            ):
                continue
            if (np.abs(xy[3:8, 0] - fact_xy[3:8, 0]) < 8).any():
                continue
            dx = int(xy[7, 0] - xy[6, 0])
            f_dx = int(fact_xy[7, 0] - fact_xy[6, 0])
            if dx * f_dx >= 0 or not np.array_equal(xy[3:8, 1], fact_xy[3:8, 1]):
                continue
            if any(
                (b := rgb_decode(im)[0]) is None
                or abs(b[0] - xx) > 2
                or abs(b[1] - yy) > 1
                for im, (xx, yy) in zip(ims[3:8], xy[3:8])
            ):
                continue
        return {
            "frames": ims,
            "ram": rr,
            "events": events,
            "actions": tape,
            "contact": np.array(contacts),
        }, np.asarray(option).tolist()
    return None, None


def build():
    ROOT.mkdir(exist_ok=True, parents=True)
    EVIDENCE.mkdir(exist_ok=True, parents=True)
    expected = read(PLAN / "cases.json")["manifest"]
    assert (
        sha(DATA / "manifest.json") == expected
        and sha(CK)
        == "c0f07ce0f9adb831005c4d2d0fb1a9c486ed8634ae767b2c89d25d3b559538e5"
    )
    if (ROOT / "cases.json").exists():
        existing = read(ROOT / "cases.json")
        assert existing["manifest"] == expected and existing["checkpoint"] == sha(CK)
        for row in existing["cases"]:
            assert (
                sha(ROOT / "cases" / row["split"] / f"{row['start']}.npz")
                == row["sha256"]
            )
        print("Verified", len(existing["cases"]), "existing case records")
        return
    with np.load(PLAN / "region-index.npz") as z:
        selected = choose(z)
    record = {
        "manifest": expected,
        "checkpoint": sha(CK),
        "selection": selected,
        "cases": [],
        "exclusions": [],
    }
    which = {k: g for g, ks in selected.items() for k in ks}
    at = 0
    game = Game()
    ale = game.ale
    try:
        for shard in read(DATA / "manifest.json")["shards"]:
            top = at + shard["frames"]
            keys = [k for k in which if at <= k < top]
            if not keys:
                at = top
                continue
            file = DATA / shard["name"]
            assert sha(file) == shard["sha256"]
            with np.load(file) as z:
                off, ids, seeds = z["offsets"], z["episode_ids"], z["episode_seeds"]
                frames, ram, actions = z["frames"], z["ram"], z["actions"]
                flags = np.stack([z[f] for f in ("life_loss", "launch", "dones")], 1)
                relaunch = z["relaunch"]
                episodes = defaultdict(list)
                for k in keys:
                    episodes[
                        int(np.searchsorted(off, k - at, side="right") - 1)
                    ].append(k)
                for i, starts in episodes.items():
                    lo, end = map(int, off[i : i + 2])
                    game.env.reset(seed=int(seeds[i]))
                    pos = lo
                    for k in sorted(starts):
                        j = k - at
                        split = which[k]
                        n = 40 if split == "test" else 9
                        if (
                            j < lo
                            or j + n > end
                            or (
                                split == "test"
                                and int(ids[i])
                                not in read(EVIDENCE.parent / "episode-splits.json")[
                                    "test"
                                ]
                            )
                        ):
                            record["exclusions"].append([k, split, "episode boundary"])
                            continue
                        while pos < j:
                            move(ale, actions[pos - i])
                            pos += 1
                        st = ale.cloneSystemState()
                        f, rr = frames[j : j + n], ram[j : j + n]
                        tape = actions[j - i : j - i + n - 1].copy()
                        ev = np.vstack(
                            [np.zeros(3, bool), flags[j - i : j - i + n - 1]]
                        )
                        rl = np.r_[False, relaunch[j - i : j - i + n - 1]]
                        assert np.array_equal(ale.getRAM(), rr[0]) and np.array_equal(
                            crop(ale.getScreenRGB()), f[0]
                        )
                        # Confirm restored factual trajectory, including all 128 RAM bytes.
                        for m, a in enumerate(tape, 1):
                            im, r0, e = move(ale, a)
                            assert (
                                np.array_equal(im, f[m])
                                and np.array_equal(r0, rr[m])
                                and np.array_equal(e, ev[m])
                            )
                        fx, fp, fw = ram_labels(rr)
                        pack = {
                            "frames": f,
                            "ram": rr,
                            "actions": tape,
                            "events": ev,
                            "relaunch": rl,
                            "state": np.frombuffer(st.serialize(), dtype=np.uint8),
                        }
                        entry = {
                            "start": k,
                            "episode": int(ids[i]),
                            "seed": int(seeds[i]),
                            "episode_step": j - lo,
                            "split": split,
                            "release": k + 7,
                            "targets": {},
                        }
                        if (
                            not ev[1:8].any()
                            and (fx[:8, 1] >= 32).all()
                            and split != "events"
                        ):
                            exposed = []
                            for col in range(18):
                                rows = np.flatnonzero(fw[0, :, col])
                                if len(rows):
                                    exposed.append((int(rows[-1]), col))
                            rng = np.random.default_rng(seed("brick-cell", k))
                            cell = (
                                exposed[int(rng.integers(len(exposed)))]
                                if exposed
                                else (-1, -1)
                            )
                            for task in OBJECTS:
                                b, opt = branch(
                                    ale,
                                    st,
                                    tape,
                                    f,
                                    rr,
                                    task,
                                    k,
                                    cell,
                                    split == "train",
                                )
                                if b is None:
                                    continue
                                pack.update({task + "_" + n: v for n, v in b.items()})
                                entry["targets"][task] = opt
                        elif split not in ("events",):
                            entry["excluded_prefix"] = (
                                "factual event, absent ball or wall region in seed/installation"
                            )
                        ale.restoreSystemState(st)
                        # ALE restores CPU state; the next advance renders from that state.
                        leaf = ROOT / "cases" / split
                        leaf.mkdir(exist_ok=True, parents=True)
                        path = leaf / f"{k}.npz"
                        np.savez_compressed(path, **pack)
                        entry["sha256"] = sha(path)
                        record["cases"].append(entry)
            at = top
    finally:
        game.env.close()
    write_json(ROOT / "cases.json", record)
    print(
        Counter(c["split"] for c in record["cases"]),
        {
            s: Counter(
                t for c in record["cases"] if c["split"] == s for t in c["targets"]
            )
            for s in selected
        },
        flush=True,
    )


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--denoising-steps", type=int, choices=[3], required=True)
    p.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    return p


if __name__ == "__main__":
    parser().parse_args()
    build()
