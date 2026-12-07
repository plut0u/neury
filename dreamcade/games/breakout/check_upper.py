"""Audit every top-row game in the already finished independent screening cohort."""

import argparse, json
from pathlib import Path
from collections import Counter
import numpy as np
import gymnasium as gym, ale_py, torch, cv2
from .policy import load
from .collect import Game
from .codec import ram_decode, rgb_decode, BRICK_Y
from neury.data import write_json


@torch.inference_mode()
def main(root):
    report = json.loads((root / "challenge.json").read_text())
    base = report["base_seed"]
    games = [c for c in report["screen"] if c["hit_top"]]
    net = load()
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    gym.register_envs(ale_py)
    g = Game()
    scores = []
    try:
        for row in games:
            g.reset(base, row["seed"] - base)
            while g.active:
                act = int(
                    net(torch.from_numpy(g.stack[None]).float() / 255).argmax(1).item()
                )
                g.advance(act, 0.25)
            assert (
                len(g.ep["actions"]) == row["moves"]
                and sum(g.ep["rewards"]) == row["score"]
            )
            c = Counter()
            for f, r in zip(g.ep["frames"], g.ep["ram"]):
                xy, _, br = ram_decode(r)
                bb, _, _, decoded, _ = rgb_decode(f)
                c["frames"] += 1
                c["exact_brick_boards"] += int(np.array_equal(br, decoded))
                if xy != (-1, -1) and xy[1] < BRICK_Y:
                    c["upper"] += 1
                    c["near"] += int(
                        bb is not None
                        and abs(bb[0] - xy[0]) <= 2
                        and abs(bb[1] - xy[1]) <= 1
                    )
            scores.append(dict(seed=row["seed"], **c))
    finally:
        g.env.close()
    stats = dict(
        screened=report["screened"],
        selection="all games that hit a top-row brick; secondary post-screen analysis; decoder frozen",
        games=scores,
        above=sum(x.get("upper", 0) for x in scores),
        near=sum(x.get("near", 0) for x in scores),
    )
    write_json(root / "upper.json", stats)
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--screen", type=Path, required=True)
    main(p.parse_args().screen)
