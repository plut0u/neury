"""Dataset conventions shared by local collection and the headless training pod."""

import numpy as np

ACTIONS = ("NOOP", "FIRE", "RIGHT", "LEFT")
FRAME_SHAPE = (88, 144, 3)
WALL_TOP = 14
WALL_BOTTOM = 32  # first stored row below the six 3-pixel brick rows


def region_masks(ball_xy):
    """Five observation bits, earliest at bit zero. Absent balls have y = -1."""
    y = np.asarray(ball_xy)[:, 1]
    windows = np.lib.stride_tricks.sliding_window_view(y, 5)
    bits = np.array([1, 2, 4, 8, 16], dtype=np.uint8)
    return {
        "above_wall_mask": ((windows >= 0) & (windows < WALL_TOP)).astype(np.uint8)
        @ bits,
        "below_wall_mask": (windows >= WALL_BOTTOM).astype(np.uint8) @ bits,
    }


def ordinary(index):
    """The common population for research verdicts, selected from simulator RAM."""
    return (
        (index["below_wall_mask"] == 31)
        & (index["life_loss_mask"] == 0)
        & (index["launch_mask"] == 0)
        & ~index["terminal"]
    )


def split_ids(episodes):
    ids = [e for e, n in episodes if n >= 5]
    if len(ids) < 3:
        raise ValueError("need at least three eligible complete games")
    perm = np.random.default_rng(2026).permutation(ids)
    k = max(1, round(len(perm) * 0.05))
    return dict(
        val=perm[:k].tolist(),
        test=perm[k : 2 * k].tolist(),
        train=perm[2 * k :].tolist(),
    )


def event_index(root, manifest, splits):
    """One record per 4-context/1-target window. Bit 3 is the action into the target."""
    split = {
        eid: i for i, key in enumerate(("train", "val", "test")) for eid in splits[key]
    }
    parts = {}
    at = 0
    weights = np.array([1, 2, 4, 8], np.uint8)
    for s in manifest["shards"]:
        with np.load(root / s["name"]) as z:
            off, ids, ball = z["offsets"], z["episode_ids"], z["ball_xy"]
            ev = {k: z[k] for k in ("life_loss", "launch", "relaunch", "dones")}
        for j, (a, b) in enumerate(zip(off[:-1], off[1:])):
            n = int(b - a) - 4
            if n <= 0:
                continue
            ix = np.arange(n, dtype=np.int32)
            rec = dict(
                start=ix + int(at + a),
                episode=np.full(n, ids[j], np.int32),
                episode_step=ix,
                split=np.full(n, split[int(ids[j])], np.uint8),
            )
            rec.update(region_masks(ball[a:b]))
            for name, flags in ev.items():
                sl = flags[a - j : b - j - 1]
                bits = (
                    np.lib.stride_tricks.sliding_window_view(sl, 4).astype(np.uint8)
                    @ weights
                )
                rec["terminal" if name == "dones" else name + "_mask"] = (
                    bits != 0 if name == "dones" else bits
                )
            for k, v in rec.items():
                parts.setdefault(k, []).append(v)
        at += s["frames"]
    return {k: np.concatenate(arr) for k, arr in parts.items()}
