"""Score frozen copies from the running SSH checkpoint mirror on the Mac."""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

import numpy as np
from neury.data import sha, write_json
from .checkpoint_check import evaluate, MONITORED


def compare(previous, current):
    if (
        previous["case_sha256"] != current["case_sha256"]
        or previous["dataset"] != current["dataset"]
    ):
        raise ValueError("comparison cases changed")
    if (
        previous["checkpoint_sha256"] == current["checkpoint_sha256"]
        or previous["step"] >= current["step"]
    ):
        raise ValueError("a newer verified checkpoint is required")
    paired = {}
    for metric in MONITORED + ("removal_f1",):
        rollout = metric in ("valid_through_8", "tracked_through_8")
        removal = metric == "removal_f1"

        def cases(q):
            if rollout:
                return q["rollout_cases"]
            return [
                x
                for x in q["one_step_cases"]
                if x["group"] == ("ordinary_removals" if removal else "ordinary")
            ]

        x, y = cases(previous), cases(current)
        if [(r["start"], r["episode"]) for r in x] != [
            (r["start"], r["episode"]) for r in y
        ]:
            raise ValueError("case pairing mismatch")
        eps = np.array([r["episode"] for r in x])
        unique = np.unique(eps)
        weights = np.random.default_rng(741).multinomial(
            len(unique), np.full(len(unique), 1 / len(unique)), size=2000
        )

        def bootstrap(rows):
            if removal:
                counts = np.array(
                    [
                        [
                            sum(r[f] for r in rows if r["episode"] == e)
                            for f in ("tp", "fp", "fn")
                        ]
                        for e in unique
                    ]
                )

                def rate(s):
                    return (
                        2
                        * s[..., 0]
                        / np.maximum(1, 2 * s[..., 0] + s[..., 1] + s[..., 2])
                    )

                return rate(counts.sum(0)), rate(weights @ counts)
            field = {
                "ball_accuracy": "ball",
                "paddle_accuracy": "paddle",
                "brick_board_accuracy": "board",
                "valid_through_8": "valid",
                "tracked_through_8": "tracked",
            }[metric]
            obs = np.array([r[field] for r in rows])
            hits = np.array([obs[eps == e].sum() for e in unique])
            n = np.array([(eps == e).sum() for e in unique])
            return obs.mean(), (weights @ hits) / (weights @ n)

        old, bs0 = bootstrap(x)
        new, bs1 = bootstrap(y)
        paired[metric] = dict(
            previous=float(old),
            current=float(new),
            delta_pp=float(100 * (new - old)),
            upper95_gain_pp=float(np.quantile(100 * (bs1 - bs0), 0.95)),
        )
    return paired


def snapshot(mirror, dest, previous_sha):
    # mirror.sh atomically renames the checkpoint, then its checksum sidecar follows.
    src = mirror / "latest.pt"
    side = mirror / "mirrored.sha256"
    if not side.exists() or not src.exists():
        return False
    digest = side.read_text().strip()
    if (
        len(digest) != 64
        or digest == previous_sha
        or time.time() - side.stat().st_mtime > 420
    ):
        return False
    tmp = dest.with_suffix(".partial")
    shutil.copyfile(src, tmp)
    if sha(tmp) != digest:
        tmp.unlink()
        return False
    os.replace(tmp, dest)
    return True


def main(a):
    start = datetime.fromisoformat(a.training_start.replace("Z", "+00:00"))
    if start.tzinfo is None:
        raise ValueError("use an ISO timestamp with timezone")
    a.out.mkdir(parents=True, exist_ok=True)
    previous = None
    intervals = []
    for minute in (15, 60, 90):
        leaf = a.out / f"minute-{minute}"
        leaf.mkdir(exist_ok=True)
        ck = leaf / "latest.pt"
        if not (leaf / "quick.json").exists():
            due = start.timestamp() + 60 * minute
            while time.time() < due:
                time.sleep(min(20, max(0, due - time.time())))
            while not snapshot(
                a.mirror, ck, previous["checkpoint_sha256"] if previous else None
            ):
                if time.time() > due + 420:
                    raise RuntimeError(
                        f"Mirror late at {minute} minutes; check SSH and checkpoint cadence"
                    )
                time.sleep(5)
            picked = datetime.now(timezone.utc).isoformat()
            evaluate(a.data, a.plan / "cases.json", ck, leaf, "mps")
            write_json(
                leaf / "sample-time.json",
                dict(
                    scheduled_minute=minute,
                    training_start=start.isoformat(),
                    snapshot_utc=picked,
                ),
            )
        result = json.loads((leaf / "quick.json").read_text())
        if previous:
            metrics = compare(previous, result)
            intervals.append(metrics)
            flat = all(
                abs(v["delta_pp"]) <= 3 and v["upper95_gain_pp"] < 5
                for v in metrics.values()
            )
            prior_flat = len(intervals) > 1 and all(
                abs(v["delta_pp"]) <= 3 for v in intervals[-2].values()
            )
            decision = (
                "recommend early stop"
                if flat and prior_flat
                else "possible plateau; review trend"
                if flat
                else "review scores and trajectory"
            )
            write_json(leaf / "trend.json", dict(metrics=metrics, assessment=decision))
            print(
                f"{minute} minute checkpoint {result['step']}: {decision}", flush=True
            )
        previous = result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--training-start", required=True)
    p.add_argument(
        "--mirror", type=Path, default=Path("runs/downloads/breakout-mirror")
    )
    p.add_argument("--out", type=Path, default=Path("runs/breakout-monitor/checks"))
    p.add_argument("--plan", type=Path, default=Path("runs/breakout-monitor"))
    p.add_argument("--data", type=Path, default=Path("data/breakout"))
    p.add_argument("--respawn-retries", required=True, type=int, choices=[0])
    p.add_argument("--denoising-steps", required=True, type=int, choices=[3])
    main(p.parse_args())
