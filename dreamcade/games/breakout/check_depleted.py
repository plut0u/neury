"""Separate, conditional decoder check. Never add screened episodes to the model dataset."""

import argparse
from pathlib import Path
import gymnasium as gym, ale_py, numpy as np, torch, cv2
from .collect import Game, write_shard
from .codec import ram_labels, rgb_decode
from .policy import load
from .inspect_data import save_clip
from neury.data import write_json


@torch.inference_mode()
def main(root, base=140003, max_games=96, above=0):
    root.mkdir(parents=True, exist_ok=True)
    if (root / "challenge.json").exists():
        raise FileExistsError(root)
    gym.register_envs(ale_py)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    net = load()
    gs = [Game() for _ in range(8)]
    scores = []
    selected = None
    try:
        for lo in range(0, max_games, 8):
            for j, g in enumerate(gs):
                g.reset(base, lo + j)
            while any(g.active for g in gs):
                active = [g for g in gs if g.active]
                acts = (
                    net(
                        torch.from_numpy(np.stack([g.stack for g in active])).float()
                        / 255
                    )
                    .argmax(1)
                    .tolist()
                )
                for g, a in zip(active, acts):
                    g.advance(a, 0.25)
            for g in gs:
                arr = np.stack(g.ep["ram"])
                _, _, br = ram_labels(arr)
                rem = br.sum((1, 2))
                meets = (
                    rem.min() <= 54
                    and (~br[:, 0]).any()
                    and int(((arr[:, 101] > 0) & (arr[:, 101] < 48)).sum()) >= above
                )
                scores.append(
                    dict(
                        seed=g.seed,
                        score=int(sum(g.ep["rewards"])),
                        moves=len(g.ep["actions"]),
                        min_remaining=int(rem.min()),
                        hit_top=bool((~br[:, 0]).any()),
                    )
                )
                if meets and selected is None:
                    selected = g.ep
            if selected is not None:
                break
    finally:
        for g in gs:
            g.env.close()
    d = dict(
        base_seed=base,
        required_above_wall_frames=above,
        screened=len(scores),
        criterion="first by episode ID with >=54/108 bricks removed and a top-row hit; finish batch of eight",
        max_games=max_games,
        epsilon=0.25,
        screen=scores,
        selected=None,
    )
    if selected:
        e = selected
        xy, pad, br = ram_labels(np.stack(e["ram"]))
        rem = br.sum((1, 2))
        counts = np.zeros(5, int)
        for i, f in enumerate(e["frames"]):
            bb, x, w, b, n = rgb_decode(f)
            counts += (
                1,
                int(np.array_equal(b, br[i])),
                int(x == pad[i]),
                int(tuple(xy[i]) != (-1, -1)),
                int(
                    bb is not None
                    and abs(xy[i, 0] - bb[0]) <= 2
                    and abs(xy[i, 1] - bb[1]) <= 1
                    and tuple(xy[i]) != (-1, -1)
                ),
            )
        pos = int(np.argmin(rem))
        events = {
            k: e[k]
            for k in ("life_loss", "launch", "relaunch", "terminated", "truncated")
        }
        gif = save_clip(
            root,
            "late-challenge",
            e["episode_id"],
            e["frames"],
            e["actions"],
            events,
            e["lives"],
            rem,
            max(0, pos - 120),
            min(len(rem), pos + 30),
        )
        d["selected"] = dict(
            seed=e["episode_seed"],
            score=int(sum(e["rewards"])),
            min_remaining=int(rem.min()),
            frames=int(counts[0]),
            brick_boards_exact=int(counts[1]),
            paddle_exact=int(counts[2]),
            ball_present=int(counts[3]),
            ball_near=int(counts[4]),
            shard=write_shard(root / "challenge.npz", [e]),
            gif=gif,
        )
    write_json(root / "challenge.json", d)
    print("screened", len(scores), "selected", d["selected"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", type=int, default=140003)
    p.add_argument("--max-games", type=int, default=96)
    p.add_argument("--above", type=int, default=0)
    a = p.parse_args()
    main(a.out, a.seed, a.max_games, a.above)
