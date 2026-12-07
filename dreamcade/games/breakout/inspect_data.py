"""Inspect complete-game shards and score RGB-only decoding on the frozen episode test split."""

import argparse, json, csv
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np
import gymnasium as gym
from PIL import Image, ImageDraw
from neury.data import sha, write_json
from .codec import objects_from_rgb, ram_labels, crop, H, W, BRICK_Y, PADDLE_Y
from .collect import ACTIONS, STEP_KEYS

from .protocol import split_ids, event_index


def number_stats(x):
    return {
        k: float(v)
        for k, v in zip(
            ["min", "p50", "p95", "max", "mean"],
            [*np.percentile(x, [0, 50, 95, 100]), np.mean(x)],
        )
    }


def save_clip(out, name, ep, fr, actions, events, lives, remaining, base, stop, step=1):
    imgs = []
    for j in range(base, stop, step):
        im = Image.new("RGB", (W * 3, H * 3 + 49), (22, 29, 36))
        im.paste(
            Image.fromarray(fr[j]).resize((W * 3, H * 3), Image.Resampling.NEAREST),
            (0, 26),
        )
        draw = ImageDraw.Draw(im)
        kind = (
            "reset"
            if j == 0
            else "+".join(k for k, v in events.items() if v[j - 1]) or "live"
        )
        draw.text(
            (7, 7),
            f"Breakout   |   game {ep}   |   decision {j}   |   {kind}",
            fill="white",
        )
        ac = "reset" if j == 0 else ACTIONS[int(actions[j - 1])]
        draw.text(
            (7, H * 3 + 31),
            f"{ac}    {int(lives[j])} lives    {int(remaining[j])}/108 bricks",
            fill="white",
        )
        imgs.append(im)
    path = out / (name + ".gif")
    imgs[0].save(
        path, save_all=True, append_images=imgs[1:], duration=90, loop=0, disposal=2
    )
    with Image.open(path) as check:
        assert check.n_frames == len(imgs)
    return dict(
        file=path.name,
        episode=ep,
        first_frame=int(base),
        last_frame=int(stop - 1),
        sha256=sha(path),
        frames=len(imgs),
    )


def replay_test(seed, fr, ram, actions, ended, loss, launch, relaunch):
    env = gym.make(
        "ALE/Breakout-v5",
        frameskip=1,
        repeat_action_probability=0.0,
        full_action_space=False,
        max_num_frames_per_episode=108000,
    )
    try:
        o, _ = env.reset(seed=int(seed))
        a = env.unwrapped.ale
        assert np.array_equal(crop(o), fr[0]) and np.array_equal(a.getRAM(), ram[0])
        seen = False
        for j, act in enumerate(actions):
            before = a.lives()
            prev = int(a.getRAM()[101])
            event = False
            again = False
            for _ in range(4):
                o, _, term, trunc, _ = env.step(int(act))
                raw = a.getRAM()
                y = int(raw[101])
                if prev == 0 and 0 < y <= 185:
                    event = True
                    again |= seen
                    seen = True
                prev = y
                if term or trunc:
                    break
            assert np.array_equal(crop(o), fr[j + 1]) and np.array_equal(
                raw, ram[j + 1]
            )
            assert (
                (term or trunc) == ended[j]
                and (before > a.lives()) == loss[j]
                and event == launch[j]
                and again == relaunch[j]
            )
    finally:
        env.close()


def main(root, out):
    m = json.loads((root / "manifest.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    episodes = []
    summaries = []
    counts = Counter()
    hist = np.zeros(4, int)
    mix = np.zeros(4, int)
    ticks = Counter()
    progress = Counter()
    all_labels = defaultdict(Counter)
    gifs = []
    for s in m["shards"]:
        p = root / s["name"]
        assert sha(p) == s["sha256"]
        with np.load(p) as d:
            off = d["offsets"]
            ids = d["episode_ids"]
            assert off[0] == 0 and off[-1] == s["frames"] and (np.diff(off) >= 2).all()
            episodes.extend((int(i), int(n)) for i, n in zip(ids, np.diff(off)))
    assert len({e for e, n in episodes}) == m["episodes"] == len(episodes)
    splits = split_ids(episodes)
    test = set(splits["test"])
    eg = int(splits["test"][0])
    replay_ids = set(splits["test"][:3])
    best = -1
    for s in m["shards"]:
        with np.load(root / s["name"]) as d:
            off = d["offsets"]
            ids = d["episode_ids"]
            seeds = d["episode_seeds"]
            dat = {
                k: d[k]
                for k in STEP_KEYS
                + ("ram", "lives", "ale_frame", "ball_xy", "paddle_x", "bricks_packed")
            }
            fr = d["frames"] if test.intersection(ids.tolist()) else None
        nf = s["frames"]
        nt = nf - len(ids)
        assert all(len(dat[k]) == nt for k in STEP_KEYS) and all(
            len(dat[k]) == nf
            for k in (
                "ram",
                "lives",
                "ale_frame",
                "ball_xy",
                "paddle_x",
                "bricks_packed",
            )
        )
        assert not (dat["actions"] >= 4).any() and np.array_equal(
            dat["terminated"] | dat["truncated"], dat["dones"]
        )
        assert np.array_equal(
            np.flatnonzero(dat["dones"]), np.cumsum(np.diff(off) - 1) - 1
        )
        rb, rp, br = ram_labels(dat["ram"])
        assert np.array_equal(rb, dat["ball_xy"]) and np.array_equal(
            rp, dat["paddle_x"]
        )
        assert np.array_equal(
            np.packbits(br.reshape(nf, 108), axis=1, bitorder="little"),
            dat["bricks_packed"],
        )
        remain = br.sum((1, 2))
        counts.update(
            {
                key: int(dat[key].sum())
                for key in (
                    "random_branch",
                    "life_loss",
                    "launch",
                    "relaunch",
                    "serve_helper",
                    "terminated",
                    "truncated",
                )
            }
        )
        ticks.update(map(int, dat["native_ticks"]))
        hist += np.bincount(dat["actions"], minlength=4)
        mix += np.bincount(dat["actions"][dat["random_branch"]], minlength=4)
        for i, (a, b) in enumerate(zip(off[:-1], off[1:])):
            ep = int(ids[i])
            ts = slice(a - i, b - i - 1)
            act = dat["actions"][ts]
            lv = dat["lives"][a:b].astype(int)
            events = {
                k: dat[k][ts]
                for k in ("life_loss", "launch", "relaunch", "terminated", "truncated")
            }
            assert np.array_equal(np.diff(lv) < 0, events["life_loss"])
            assert np.array_equal(
                np.diff(dat["ale_frame"][a:b]), dat["native_ticks"][ts]
            )
            assert events["launch"].sum() == events["relaunch"].sum() + 1
            if events["terminated"][-1]:
                assert lv[-1] == 0
            hits = int(108 - remain[a:b].min())
            score = int(dat["rewards"][ts].sum())
            re = remain[a:b]
            summaries.append(
                dict(
                    episode=ep,
                    seed=int(seeds[i]),
                    split=next(k for k, v in splits.items() if ep in v),
                    moves=len(act),
                    score=score,
                    max_removed=hits,
                    large_refills=int((np.diff(re) > 50).sum()),
                    top_row=int((~br[a:b, 0]).any()),
                    above_wall=int(((rb[a:b, 1] >= 0) & (rb[a:b, 1] < BRICK_Y)).any()),
                )
            )
            for cut in (20, 54, 81, 100):
                progress[str(cut)] += int(hits >= cut)
            # Four context frames and one target, each interval included in the tag.
            fl = events["life_loss"] | events["launch"]
            if len(act) >= 4:
                mask = np.lib.stride_tricks.sliding_window_view(fl, 4).any(1)
                counts["clean_windows"] += int((~mask & ~dat["dones"][ts][3:]).sum())
                counts["event_windows"] += int(mask.sum())
            if ep not in test:
                continue
            assert fr.shape == (nf, H, W, 3) and fr.dtype == np.uint8
            if ep in replay_ids:
                replay_test(
                    seeds[i],
                    fr[a:b],
                    dat["ram"][a:b],
                    act,
                    dat["dones"][ts],
                    events["life_loss"],
                    events["launch"],
                    events["relaunch"],
                )
            lastp = None
            for k in range(a, b):
                ram_ball = tuple(rb[k])
                present = ram_ball != (-1, -1)
                balls, paddles, bp = objects_from_rgb(fr[k])
                ncand = len(balls)
                ball = balls[0] if ncand == 1 else None
                x, pw = paddles[0] if len(paddles) == 1 else (-1, 0)
                pred = ball[:2] if ball else None
                clear = (
                    present
                    and 3 <= ram_ball[0] <= W - 5
                    and BRICK_Y + 21 <= ram_ball[1] <= PADDLE_Y - 4
                )
                tol = (
                    pred is not None
                    and present
                    and abs(int(pred[0]) - int(ram_ball[0])) <= 2
                    and abs(int(pred[1]) - int(ram_ball[1])) <= 1
                )
                inc = k - a - 1
                ev = (
                    "reset"
                    if inc < 0
                    else "terminal"
                    if dat["dones"][ts][inc]
                    else "life_loss"
                    if events["life_loss"][inc]
                    else "relaunch"
                    if events["relaunch"][inc]
                    else "first_launch"
                    if events["launch"][inc]
                    else "ordinary"
                )
                for cat in (
                    "all",
                    ev,
                    "clear_field" if clear else "outside_clear_field",
                ):
                    q = all_labels[cat]
                    q.update(
                        dict(
                            frames=1,
                            ram_present=int(present),
                            pixel_unique=int(pred is not None),
                            exact_present=int(pred == ram_ball),
                            near_present=int(tol),
                            absent_correct=int(
                                not present and pred is None and ncand == 0
                            ),
                            ball_2x2=int(ball is not None and ball[2:] == (2, 2)),
                            ambiguous=int(ncand > 1),
                            paddle_multiple=int(len(paddles) > 1),
                            paddle_missing=int(len(paddles) == 0),
                            paddle_exact=int(x == rp[k]),
                            paddle_near=int(abs(x - int(rp[k])) <= 2),
                            bricks_exact=int(np.array_equal(bp, br[k])),
                            correct_bits=int((bp == br[k]).sum()),
                        )
                    )
                if lastp is not None:
                    gt = br[k - 1] & ~br[k]
                    got = lastp & ~bp
                    all_labels["all"].update(
                        dict(
                            removed_tp=int((gt & got).sum()),
                            removed_fp=int((~gt & got).sum()),
                            removed_fn=int((gt & ~got).sum()),
                        )
                    )
                lastp = bp
            if ep == eg:
                gifs.append(
                    save_clip(
                        out,
                        "replay",
                        ep,
                        fr[a:b],
                        act,
                        events,
                        lv,
                        re,
                        0,
                        min(150, b - a),
                    )
                )
                e = int(np.flatnonzero(events["life_loss"])[0]) + 1
                gifs.append(
                    save_clip(
                        out,
                        "life-loss-and-relaunch",
                        ep,
                        fr[a:b],
                        act,
                        events,
                        lv,
                        re,
                        max(0, e - 22),
                        min(b - a, e + 40),
                    )
                )
                gifs.append(
                    save_clip(
                        out,
                        "terminal",
                        ep,
                        fr[a:b],
                        act,
                        events,
                        lv,
                        re,
                        max(0, b - a - 42),
                        b - a,
                    )
                )
            if hits > best:
                best = hits
                pos = int(np.argmin(re))
                late = save_clip(
                    out,
                    "depleted-wall",
                    ep,
                    fr[a:b],
                    act,
                    events,
                    lv,
                    re,
                    max(0, pos - 84),
                    min(b - a, pos + 42),
                )
        print("Inspected", s["name"], flush=True) if len(summaries) % 75 == 0 else None
    gifs.append(late)
    assert sum(v["moves"] for v in summaries) == m["transitions"] and m["frames"] == m[
        "transitions"
    ] + len(summaries)
    assert sum(ticks.values()) == m["transitions"] and set(ticks) <= set(range(1, 5))
    assert m["frames"] == sum(n for ep, n in episodes) and len(gifs) == 4
    with (out / "episodes.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=summaries[0])
        w.writeheader()
        w.writerows(summaries)
    report = dict(
        data_sha256=sha(root / "manifest.json"),
        frames=m["frames"],
        transitions=m["transitions"],
        episodes=len(summaries),
        shards=len(m["shards"]),
        shard_bytes=sum((root / s["name"]).stat().st_size for s in m["shards"]),
        shape=m["frame_shape"],
        actions=dict(zip(ACTIONS, map(int, hist))),
        random_actions=dict(zip(ACTIONS, map(int, mix))),
        counts=counts,
        ticks=ticks,
        native_frames=sum(k * v for k, v in ticks.items()),
        splits={k: len(v) for k, v in splits.items()},
        episode_length=number_stats([v["moves"] for v in summaries]),
        returns=number_stats([v["score"] for v in summaries]),
        bricks_removed=number_stats([v["max_removed"] for v in summaries]),
        episodes_at_least_removed=progress,
        hit_top_row=sum(v["top_row"] for v in summaries),
        above_wall=sum(v["above_wall"] for v in summaries),
        large_refills=sum(v["large_refills"] for v in summaries),
        labels=dict(all_labels),
        pixel_holdout_episodes=sorted(test),
        reproduced_games=sorted(replay_ids),
        gifs=gifs,
    )
    index = event_index(root, m, splits)
    np.savez_compressed(out / "window-index.npz", **index)
    clean = (
        (index["life_loss_mask"] == 0)
        & (index["launch_mask"] == 0)
        & ~index["terminal"]
    )
    assert int(clean.sum()) == counts["clean_windows"]
    report["window_splits"] = {
        k: dict(
            total=int((index["split"] == i).sum()),
            clean=int((clean & (index["split"] == i)).sum()),
        )
        for i, k in enumerate(("train", "val", "test"))
    }
    write_json(out / "inspection.json", report)
    write_json(out / "episode-splits.json", splits)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("labels", "gifs", "pixel_holdout_episodes")
            },
            indent=2,
        )
    )
    print(json.dumps(all_labels["all"], indent=2))
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    main(a.data, a.out)
