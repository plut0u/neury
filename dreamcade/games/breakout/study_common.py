"""Shared data, sampler, and frozen eligibility for the paired Breakout experiment."""

import hashlib
from contextlib import contextmanager

import numpy as np
import torch

from neury import editing as ed
from neury.data import sha, write_json
from neury.model import append_frame, pixels
from neury.train import load

from .checkpoint_check import ema_model, noise, read
from .codec import objects_from_rgb, ram_labels
from .study_cases import BLOCKS, CK, EVIDENCE, HORIZONS, ROOT, parser

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
CHECKSUM = "c0f07ce0f9adb831005c4d2d0fb1a9c486ed8634ae767b2c89d25d3b559538e5"


def model():
    assert sha(CK) == CHECKSUM
    return ema_model(load(CK), DEVICE)


def cases(split):
    items = []
    for row in read(ROOT / "cases.json")["cases"]:
        if row["split"] != split:
            continue
        file = ROOT / "cases" / split / f"{row['start']}.npz"
        assert sha(file) == row["sha256"]
        with np.load(file) as z:
            d = {name: z[name] for name in z.files if name != "state"}
        d.update(row)
        for task in ["", *row["targets"]]:
            prefix = task + "_" if task else ""
            d[prefix + "labels"] = ram_labels(d[prefix + "ram"])
        items.append(d)
    return sorted(items, key=lambda d: d["start"])


def chunks(items, n=8):
    for i in range(0, len(items), n):
        yield items[i : i + n]


def context(items, j, prefix=""):
    a = np.stack([d[prefix + "frames"][j - 4 : j] for d in items])
    return torch.from_numpy(a).to(DEVICE).permute(0, 1, 4, 2, 3).float() / 127.5 - 1


def actions(items, j, corrected=False, prefix=""):
    a = np.stack([d[prefix + "actions"][j - 4 : j] for d in items]).copy()
    if corrected and 0 <= 6 - (j - 4) < 4:
        a[:, 6 - (j - 4)] = [d["paddle_actions"][6] for d in items]
    return torch.tensor(a, device=DEVICE, dtype=torch.long)


def draw(items, j):
    return noise([d["start"] for d in items], j - 4, DEVICE)


def target(d, task, j, alt=True):
    xy, px, br = d[(task + "_" if alt else "") + "labels"]
    if task == "brick":
        r, c = d["targets"]["brick"]
        return (c * 8, 14 + r * 3)
    if task == "paddle":
        return (int(px[j]), 80)
    return tuple(map(int, xy[j]))


def near(b, xy):
    return b is not None and abs(b[0] - xy[0]) <= 2 and abs(b[1] - xy[1]) <= 1


def observe(im):
    balls, paddles, wall = objects_from_rgb(im)
    return {
        "balls": [list(b[:2]) for b in balls],
        "paddles": [list(v) for v in paddles],
        "wall": wall,
    }


def score(d, j, obs, task, alt=True):
    xy, px, board = d[(task + "_" if alt else "") + "labels"]
    balls, pads, wall = obs["balls"], obs["paddles"], obs["wall"]
    bh = bool(len(balls) == 1 and near(balls[0], xy[j]) and tuple(xy[j]) != (-1, -1))
    ph = bool(len(pads) == 1 and abs(pads[0][0] - px[j]) <= 2)
    wh = bool(np.array_equal(wall, board[j]))
    if task == "brick":
        r, c = d["targets"][task]
        hit = bool(wall[r, c] == board[j, r, c])
        rest = int((wall != board[j]).sum()) - int(not hit) == 0
        collateral = bool(bh and ph and rest)
    else:
        hit = ph if task == "paddle" else bh
        rest = wh
        collateral = bool(wh and (bh if task == "paddle" else ph))
    return {
        "hit": hit,
        "ball": bh,
        "paddle": ph,
        "board": wh,
        "rest": rest,
        "protected": collateral,
        "legal": bool(
            len(pads) == 1
            and len(balls) == 1
            and 0 <= balls[0][0] < 144
            and 0 <= balls[0][1] < 88
        ),
        "duplicates": len(pads) > 1 if task == "paddle" else len(balls) > 1,
    }


def ordinary_future(d, prefix, h):
    pos = d[prefix + "labels"][0][7 : 8 + h]
    return bool((pos[:, 1] >= 32).all() and not d[prefix + "events"][7 : 8 + h].any())


@contextmanager
def capture(net):
    with ed.capture(net) as maps:
        extra = []
        for b in BLOCKS:
            if b not in maps:
                maps[b] = []
                extra.append(
                    getattr(net, b).register_forward_hook(
                        lambda module, args, v, b=b: maps[b].append(v)
                    )
                )
        try:
            yield maps
        finally:
            for handle in extra:
                handle.remove()


def reference_audit():
    """Independent ALE RGB observability and event strata for the same fixed cases."""
    result = []
    for d in cases("test"):
        for obj in d["targets"]:
            prefix = obj + "_"
            events = d[prefix + "events"]
            ref = [observe(im) for im in d[prefix + "frames"][8:]]
            for h in HORIZONS:
                if obj == "ball" and h > 8:
                    continue
                scores = [score(d, j, o, obj) for j, o in enumerate(ref[:h], 8)]
                result.append(
                    dict(
                        start=d["start"],
                        task=obj,
                        h=h,
                        target_rgb_through=all(v["hit"] for v in scores),
                        target_rgb_endpoint=scores[-1]["hit"],
                        full_board_rgb_through=all(v["board"] for v in scores),
                        first_life_loss=next(
                            (j for j in range(1, h + 1) if events[7 + j, 0]), None
                        ),
                        first_relaunch=next(
                            (j for j in range(1, h + 1) if events[7 + j, 1]), None
                        ),
                    )
                )
    write_json(EVIDENCE / "reference-observability.json", result)


@torch.inference_mode()
def freeze():
    lock = EVIDENCE / "frozen-masks.json"
    expected = {}
    verified = set()
    if lock.exists():
        frozen = read(lock)
        assert frozen["checkpoint"] == sha(CK) and frozen["manifest"] == sha(
            ROOT / "cases.json"
        )
        assert frozen["noise_backend"] == str(DEVICE)
        expected = {r["start"]: r for r in frozen["rows"]}
        for k, row in expected.items():
            cache = ROOT / "raw" / f"{k}.npz"
            if cache.is_file() and sha(cache) == row["raw_sha256"]:
                verified.add(k)
        if len(verified) == len(expected):
            print("Verified frozen masks and unedited archives", sha(lock))
            return
    net = model()
    data = cases("test")
    leaf = ROOT / "raw"
    leaf.mkdir(exist_ok=True)
    rows = []
    for batch in chunks(data):
        if expected and all(d["start"] in verified for d in batch):
            rows.extend(expected[d["start"]] for d in batch)
            continue
        ctx = context(batch, 4)
        ims = []
        inst = []
        hashes = []
        for j in range(4, 40):
            z = draw(batch, j)
            hashes.append(
                [hashlib.sha256(v.tobytes()).hexdigest() for v in z.cpu().numpy()]
            )
            y = ed.prefixes(net, ctx, actions(batch, j), z)[-1]
            ims.append(pixels(y))
            ctx = append_frame(ctx, y)
            if j < 8:
                inst.append(y.cpu().numpy())
        for i, d in enumerate(batch):
            k = d["start"]
            frames = np.array(ims)[:, i]
            file = leaf / f"{k}.npz"
            pending = file.with_suffix(".partial.npz")
            np.savez_compressed(
                pending,
                frames=frames,
                installation=np.array(inst)[:, i],
                noise_sha256=np.array(hashes)[:, i],
            )
            record = {
                "start": k,
                "episode": d["episode"],
                "targets": d["targets"],
                "source_sha256": d["sha256"],
                "raw_sha256": sha(pending),
                "noise_sha256": np.array(hashes)[:, i].tolist(),
                "masks": {},
            }
            obs = [observe(img) for img in frames[4:]]
            for task in d["targets"]:
                prefix = task + "_"
                masks = {}
                for h in HORIZONS:
                    if task == "ball" and h > 8:
                        continue
                    tracked = all(
                        score(d, j, o, task, False)[
                            "board" if task == "brick" else task
                        ]
                        for j, o in enumerate(obs[:h], 8)
                    )
                    eligible_ref = ordinary_future(d, "", h) and ordinary_future(
                        d, prefix, h
                    )
                    contact = False
                    if task == "brick":
                        r, c = d["targets"]["brick"]
                        contact = bool(
                            d["brick_contact"][4 : 8 + h].any()
                            or not d["labels"][2][4 : 8 + h, r, c].all()
                            or d["brick_labels"][2][4 : 8 + h, r, c].any()
                        )
                    masks[str(h)] = {
                        "tracked": bool(tracked),
                        "reference_ok": eligible_ref,
                        "contact": contact,
                        "use": bool(
                            eligible_ref
                            and not contact
                            and (task == "paddle" or tracked)
                        ),
                    }
                record["masks"][task] = masks
            if expected and record != expected[k]:
                raise ValueError(f"Replayed case {k} differs from its frozen evidence")
            pending.replace(file)
            rows.append(record)
    if expected:
        assert rows == frozen["rows"]
        return
    write_json(
        EVIDENCE / "frozen-masks.json",
        {
            "checkpoint": CHECKSUM,
            "manifest": sha(ROOT / "cases.json"),
            "noise_backend": str(DEVICE),
            "steps": 3,
            "retries": 0,
            "rows": rows,
        },
    )
    print("Frozen", len(rows), "rows", sha(EVIDENCE / "frozen-masks.json"), flush=True)


if __name__ == "__main__":
    parser().parse_args()
    freeze()
    reference_audit()
