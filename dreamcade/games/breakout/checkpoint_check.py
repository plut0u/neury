"""Fixed-seed, batch-one-label baseline checks on the Mac during a Breakout rental."""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from neury.data import sha, write_json
from neury.model import UNet, append_frame, generate, pixels
from neury.train import device_for, load

from .codec import objects_from_rgb, rgb_decode
from .protocol import FRAME_SHAPE, WALL_TOP, event_index, ordinary, split_ids

HORIZON = 8
MONITORED = (
    "ball_accuracy",
    "paddle_accuracy",
    "brick_board_accuracy",
    "valid_through_8",
    "tracked_through_8",
)


def read(path):
    return json.loads(Path(path).read_text())


def contiguous_starts(index, eligible, length):
    ok = np.lib.stride_tricks.sliding_window_view(eligible, length).all(1)
    last = length - 1
    ok &= index["episode"][: len(ok)] == index["episode"][last:]
    ok &= index["start"][last:] - index["start"][: len(ok)] == last
    return index["start"][: len(ok)][ok]


def make_cases(data, output, split="val"):
    final = split == "test"
    horizon = 32 if final else HORIZON
    m = read(data / "manifest.json")
    episodes = []
    changed = []
    for s in m["shards"]:
        with np.load(data / s["name"]) as z:
            offsets = z["offsets"]
            ids = z["episode_ids"]
            packed = z["bricks_packed"]
            for i, (lo, hi) in enumerate(zip(offsets[:-1], offsets[1:])):
                episodes.append((int(ids[i]), int(hi - lo)))
                if hi - lo >= 5:
                    changed.append(
                        ((packed[lo + 3 : hi - 1] & ~packed[lo + 4 : hi]) != 0).any(1)
                    )
    idx = event_index(data, m, split_ids(episodes))
    removed = np.concatenate(changed)
    assert len(removed) == len(idx["start"])
    rng = np.random.default_rng(730)

    def draw(starts, n):
        return sorted(rng.choice(starts, min(len(starts), n), replace=False).tolist())

    val = idx["split"] == (2 if final else 1)
    clean = ordinary(idx)
    groups = {
        "ordinary": val & clean,
        "ordinary_removals": val & clean & removed,
        "above_wall_diagnostic": val & (idx["above_wall_mask"] != 0),
        "life_or_launch_diagnostic": val
        & ((idx["launch_mask"] != 0) | (idx["life_loss_mask"] != 0)),
    }
    if final:
        groups.update(
            life_loss=val & (idx["life_loss_mask"] != 0),
            relaunch=val & (idx["relaunch_mask"] != 0),
            terminal=val & idx["terminal"],
        )
    sizes = {
        "ordinary": 1024 if final else 256,
        "ordinary_removals": 1024 if final else 256,
    }
    sampled = {
        k: draw(idx["start"][mask], sizes.get(k, 64 if final else 32))
        for k, mask in groups.items()
    }
    sampled["rollout"] = draw(
        contiguous_starts(idx, val & clean, horizon), 96 if final else 48
    )
    regions = {}
    for code, name in enumerate(("train", "val", "test")):
        split_mask = idx["split"] == code
        regions[name] = dict(
            windows=int(split_mask.sum()),
            ordinary=int((split_mask & clean).sum()),
            above=int((split_mask & (idx["above_wall_mask"] != 0)).sum()),
            above_target=int((split_mask & (idx["above_wall_mask"] >= 16)).sum()),
        )
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output / "region-index.npz", **idx)
    cases = dict(
        manifest=sha(data / "manifest.json"),
        seed=730,
        noise_seed=904,
        split=split,
        horizon=horizon,
        regions=regions,
        cases=sampled,
    )
    if final:
        # Permute the requested action only. Histories, context and initial noise stay paired.
        cases["shuffle_donors"] = rng.permutation(sampled["ordinary"]).tolist()
        cases["gif_cases"] = rng.choice(sampled["rollout"], 3, replace=False).tolist()
    challenge = Path("runs/breakout-challenge/challenge.npz")
    if challenge.exists():
        with np.load(challenge) as z:
            y = z["ball_xy"][:, 1]
            assert len(z["episode_ids"]) == 1
            pool = np.flatnonzero((y[4:] >= 0) & (y[4:] < WALL_TOP))
        cases["calibration_challenge"] = dict(
            path=str(challenge), sha256=sha(challenge), starts=draw(pool, 32)
        )
    write_json(output / "cases.json", cases)
    return cases


def clips(data, casefile):
    m = read(data / "manifest.json")
    wants = {}
    for name, ids in casefile["cases"].items():
        horizon = casefile["horizon"] if name == "rollout" else 1
        for k in ids:
            wants[k] = max(horizon, wants.get(k, 0))
    out = {}
    at = 0
    for s in m["shards"]:
        stop = at + s["frames"]
        ks = [k for k in wants if at <= k < stop]
        if ks:
            path = data / s["name"]
            if sha(path) != s["sha256"]:
                raise ValueError(f"checksum: {path}")
            with np.load(path) as z:
                f = z["frames"]
                acts = z["actions"]
                off = z["offsets"]
                ep = z["episode_ids"]
                ball = z["ball_xy"]
                paddle = z["paddle_x"]
                bricks = (
                    np.unpackbits(z["bricks_packed"], axis=1, bitorder="little")[
                        :, :108
                    ]
                    .reshape(-1, 6, 18)
                    .astype(bool)
                )
                for k in ks:
                    j = k - at
                    end = j + 4 + wants[k]
                    i = int(np.searchsorted(off, j, side="right") - 1)
                    assert end <= off[i + 1]
                    out[k] = dict(
                        frames=f[j:end].copy(),
                        actions=acts[j - i : end - 1 - i].copy(),
                        ep=int(ep[i]),
                        ball=ball[j:end].copy(),
                        paddle=paddle[j:end].copy(),
                        bricks=bricks[j:end].copy(),
                    )
        at = stop
    assert set(out) == set(wants)
    return out


def score(img, record, j):
    balls, paddles, bricks = objects_from_rgb(img)
    ball = balls[0] if len(balls) == 1 else None
    paddle = paddles[0][0] if len(paddles) == 1 else -1
    truth = record["ball"][j]
    visible = tuple(truth) != (-1, -1)
    ball_ok = bool(
        visible
        and ball
        and abs(int(truth[0]) - ball[0]) <= 2
        and abs(int(truth[1]) - ball[1]) <= 1
    )
    paddle_ok = paddle >= 0 and abs(paddle - int(record["paddle"][j])) <= 2
    old = record["bricks"][j - 1]
    gt = record["bricks"][j]
    remove = old & ~bricks
    actual = old & ~gt
    return dict(
        ball=int(ball_ok),
        visible=int(visible),
        missing_ball=int(not balls),
        duplicate_ball=int(len(balls) > 1),
        missing_paddle=int(not paddles),
        duplicate_paddle=int(len(paddles) > 1),
        paddle=int(paddle_ok),
        board=int(np.array_equal(bricks, gt)),
        tp=int((remove & actual).sum()),
        fp=int((remove & ~actual).sum()),
        fn=int((~remove & actual).sum()),
    )


def rates(rows):
    if not rows:
        return dict(
            n=0,
            ball_accuracy=None,
            paddle_accuracy=None,
            brick_board_accuracy=None,
            removal_f1=None,
        )
    s = Counter()
    for r in rows:
        for k in (
            "ball",
            "visible",
            "paddle",
            "board",
            "tp",
            "fp",
            "fn",
            "missing_ball",
            "duplicate_ball",
            "missing_paddle",
            "duplicate_paddle",
        ):
            s[k] += r[k]
    den = 2 * s["tp"] + s["fp"] + s["fn"]
    return dict(
        n=len(rows),
        ball_accuracy=s["ball"] / s["visible"] if s["visible"] else None,
        paddle_accuracy=s["paddle"] / len(rows),
        brick_board_accuracy=s["board"] / len(rows),
        removal_f1=2 * s["tp"] / den if den else None,
        counts=dict(s),
    )


def noise(keys, h, dev):
    # Per-window independent stream keeps the same case paired across checkpoints and strata.
    arr = []
    for k in keys:
        g = torch.Generator(device=dev).manual_seed(904 + int(k) * 37 + h)
        arr.append(torch.randn((3, *FRAME_SHAPE[:2]), device=dev, generator=g))
    return torch.stack(arr)


def physical(previous, current):
    b, p, _, wall, _ = current
    old, op, _, ow, _ = previous
    if b is None or old is None or p < 0 or op < 0:
        return False
    return (
        b[1] >= 32
        and abs(b[0] - old[0]) <= 14
        and abs(b[1] - old[1]) <= 8
        and b[:2] != old[:2]
        and abs(p - op) <= 26
        and not (wall & ~ow).any()
    )


def ema_model(checkpoint, device):
    model = UNet.from_config(checkpoint["config"])
    model.load_state_dict(checkpoint["ema"], strict=True)
    return model.to(device).eval().requires_grad_(False)


def baseline_panel(seed, prediction, reference, move):
    width, height = 288, 176
    image = Image.new("RGB", (width * 3, height + 24), (24, 24, 32))
    draw = ImageDraw.Draw(image)
    for i, (title, frame) in enumerate(
        zip(("Copy last", "Raw EMA", "ALE"), (seed, prediction, reference))
    ):
        left = width * i
        draw.text((left + 6, 4), f"{title}   +{move}", fill="white")
        image.paste(
            Image.fromarray(frame).resize((width, height), Image.Resampling.NEAREST),
            (left, 24),
        )
    return image


def noise_hashes(tensor):
    return [hashlib.sha256(x.tobytes()).hexdigest() for x in tensor.cpu().numpy()]


@torch.inference_mode()
def evaluate(data, case_path, checkpoint, out, device):
    casefile = read(case_path)
    pk = load(checkpoint)
    cfg = pk["config"]
    dev = device_for(device)
    if not (
        casefile["manifest"] == pk["dataset"] == sha(data / "manifest.json")
        and cfg.get("game") == "breakout"
        and tuple(cfg.get("frame_shape", [])) == FRAME_SHAPE
    ):
        raise ValueError("checkpoint/dataset mismatch")
    model = ema_model(pk, dev)
    samples = clips(data, casefile)
    groups = dict(casefile["cases"])
    final = casefile["split"] == "test"
    horizon = casefile["horizon"]
    out.mkdir(parents=True, exist_ok=True)
    raw = out / "predictions"
    raw.mkdir(exist_ok=True)
    panels = {k: [] for k in casefile.get("gif_cases", [])}
    if "calibration_challenge" in casefile:
        extra = casefile["calibration_challenge"]
        path = Path(extra["path"])
        if sha(path) != extra["sha256"]:
            raise ValueError("diagnostic challenge changed")
        keys = []
        with np.load(path) as z:
            frames, acts, balls, paddles = (
                z["frames"],
                z["actions"],
                z["ball_xy"],
                z["paddle_x"],
            )
            bricks = (
                np.unpackbits(z["bricks_packed"], axis=1, bitorder="little")[:, :108]
                .reshape(-1, 6, 18)
                .astype(bool)
            )
            for j in extra["starts"]:
                k = 1_000_000_000 + j
                end = j + 5
                keys.append(k)
                samples[k] = dict(
                    frames=frames[j:end],
                    actions=acts[j : end - 1],
                    ep=int(z["episode_seeds"][0]),
                    ball=balls[j:end],
                    paddle=paddles[j:end],
                    bricks=bricks[j:end],
                )
        groups["above_wall_calibration_only"] = keys
    bs = 8
    results = {}
    details = []
    roll = []

    def inputs(ks):
        return (
            torch.from_numpy(np.stack([samples[k]["frames"][:4] for k in ks]))
            .to(dev)
            .permute(0, 1, 4, 2, 3)
            .float()
            / 127.5
            - 1
        )

    def actions(ks, h):
        return torch.tensor(
            np.stack([samples[k]["actions"][h : h + 4] for k in ks]),
            dtype=torch.long,
            device=dev,
        )

    for label, ks in groups.items():
        if label == "rollout":
            continue
        rows = []
        copy = []
        sim = []
        shuffled = []
        batch_frames, batch_noise, batch_shuffled = [], [], []
        for i in range(0, len(ks), bs):
            ids = ks[i : i + bs]
            ctx = inputs(ids)
            shared = noise(ids, 0, dev)
            act = actions(ids, 0)
            pred = pixels(generate(model, ctx, act, initial=shared, steps=3))
            batch_frames.append(pred)
            batch_noise.extend(noise_hashes(shared))
            if final and label == "ordinary":
                donor_ids = casefile["shuffle_donors"][i : i + len(ids)]
                alt = act.clone()
                alt[:, -1] = actions(donor_ids, 0)[:, -1]
                wrong = pixels(generate(model, ctx, alt, initial=shared, steps=3))
                batch_shuffled.append(wrong)
                for k, donor, im in zip(ids, donor_ids, wrong):
                    v = score(im, samples[k], 4)
                    shuffled.append(v)
                    details.append(
                        dict(
                            start=k,
                            episode=samples[k]["ep"],
                            group="ordinary_action_shuffle",
                            requested=int(samples[k]["actions"][3]),
                            shuffled=int(samples[donor]["actions"][3]),
                            **v,
                        )
                    )
            for k, im in zip(ids, pred):
                rec = samples[k]
                v = score(im, rec, 4)
                rows.append(v)
                details.append(dict(start=k, episode=rec["ep"], group=label, **v))
                copy.append(score(rec["frames"][3], rec, 4))
                sim.append(score(rec["frames"][4], rec, 4))
        results[label] = dict(
            model=rates(rows), copy_last=rates(copy), simulator=rates(sim)
        )
        if shuffled:
            results[label]["action_shuffle"] = rates(shuffled)
        if batch_frames:
            arrays = {
                "frames": np.concatenate(batch_frames),
                "starts": np.asarray(ks),
                "actions": np.stack([samples[k]["actions"][:4] for k in ks]),
                "noise_sha256": np.asarray(batch_noise),
            }
            if batch_shuffled:
                arrays["shuffled_frames"] = np.concatenate(batch_shuffled)
                arrays["shuffled_actions"] = np.array(
                    [samples[k]["actions"][3] for k in casefile["shuffle_donors"]]
                )
            np.savez_compressed(raw / f"{label}.npz", **arrays)
    ks = casefile["cases"]["rollout"]
    for i in range(0, len(ks), bs):
        ids = ks[i : i + bs]
        ctx = inputs(ids)
        prev = [rgb_decode(samples[k]["frames"][3]) for k in ids]
        simprev = prev.copy()
        good = np.ones(len(ids), bool)
        gtgood = good.copy()
        track = good.copy()
        raw_moves, move_hashes = [], []
        for h in range(horizon):
            shared = noise(ids, h, dev)
            pred = generate(model, ctx, actions(ids, h), initial=shared, steps=3)
            frames = pixels(pred)
            raw_moves.append(frames)
            move_hashes.append(noise_hashes(shared))
            for j, (k, img) in enumerate(zip(ids, frames)):
                rec = samples[k]
                if k in panels:
                    panels[k].append(
                        baseline_panel(
                            rec["frames"][3], img, rec["frames"][h + 4], h + 1
                        )
                    )
                v = score(img, rec, h + 4)
                decoded = rgb_decode(img)
                sdec = rgb_decode(rec["frames"][h + 4])
                good[j] &= physical(prev[j], decoded)
                gtgood[j] &= physical(simprev[j], sdec)
                track[j] &= bool(v["ball"] and v["paddle"] and v["board"])
                prev[j] = decoded
                simprev[j] = sdec
            ctx = append_frame(ctx, pred)
        np.savez_compressed(
            raw / f"rollout-{i:04d}.npz",
            starts=np.asarray(ids),
            frames=np.stack(raw_moves, axis=1),
            noise_sha256=np.asarray(move_hashes).T,
            actions=np.stack([samples[k]["actions"][: horizon + 3] for k in ids]),
        )
        roll.extend(
            dict(
                start=k,
                episode=samples[k]["ep"],
                valid=int(a),
                tracked=int(b),
                sim_valid=int(c),
            )
            for k, a, b, c in zip(ids, good, track, gtgood)
        )
    results["short_rollout" if not final else "rollout"] = dict(
        n=len(roll),
        horizon=horizon,
        **{
            key: sum(r[k] for r in roll) / len(roll)
            for key, k in [
                (f"valid_through_{horizon}", "valid"),
                (f"tracked_through_{horizon}", "tracked"),
                (f"sim_valid_through_{horizon}", "sim_valid"),
            ]
        },
    )
    for k, frames in panels.items():
        frames[0].save(
            out / f"ordinary-{k}.gif",
            save_all=True,
            append_images=frames[1:],
            duration=125,
            loop=0,
        )
    write_json(
        out / ("baseline.json" if final else "quick.json"),
        dict(
            step=pk["step"],
            checkpoint_sha256=sha(checkpoint),
            weights="ema",
            dataset=pk["dataset"],
            case_sha256=sha(case_path),
            device=str(dev),
            split=casefile["split"],
            steps=3,
            retries=0,
            results=results,
            one_step_cases=details,
            rollout_cases=roll,
        ),
    )
    print(
        json.dumps(
            dict(
                step=pk["step"],
                ordinary=results["ordinary"]["model"],
                rollout=results["rollout" if final else "short_rollout"],
                above_wall=results["above_wall_diagnostic"]["model"],
            ),
            indent=2,
        )
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=["freeze", "score"])
    p.add_argument("--data", type=Path, default=Path("data/breakout"))
    p.add_argument("--plan", type=Path, default=Path("runs/breakout-monitor"))
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--split", choices=("val", "test"), default="val")
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=["mps", "cpu"], default="mps")
    p.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    p.add_argument("--denoising-steps", type=int, choices=[3], required=True)
    a = p.parse_args()
    if a.cmd == "freeze":
        if a.split == "test" and a.plan == Path("runs/breakout-monitor"):
            p.error("use a separate --plan directory for the held-out baseline")
        x = make_cases(a.data, a.plan, a.split)
        print(x["regions"], {k: len(v) for k, v in x["cases"].items()})
        return
    if not a.checkpoint or not a.out:
        p.error("score needs --checkpoint and --out")
    evaluate(a.data, a.plan / "cases.json", a.checkpoint, a.out, a.device)


if __name__ == "__main__":
    main()
