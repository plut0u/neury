"""Replay the twenty original simulator failures from reset and audit the actual pixels."""

from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from neury.data import sha, write_json

from .checkpoint_check import clips, physical, read
from .codec import BRICK_COLORS, PADDLE_Y, RED, X0, Y0, W, crop, rgb_decode
from .collect import Game

DATA = Path("data/breakout")
BASE = Path("runs/breakout-final-baseline")
EVIDENCE = Path(__file__).parent / "evidence" / "audit"


def replay_native(targets):
    """Capture source screens around failures, verifying RGB, native time and all RAM bytes."""
    records = {}
    at = 0
    env = Game()
    try:
        for sh in read(DATA / "manifest.json")["shards"]:
            file = DATA / sh["name"]
            stop = at + sh["frames"]
            keys = [k for k in targets if at <= k < stop]
            if keys:
                assert sha(file) == sh["sha256"]
                with np.load(file) as z:
                    offsets = z["offsets"]
                    grouped = defaultdict(list)
                    for k in keys:
                        i = int(np.searchsorted(offsets, k - at, side="right") - 1)
                        grouped[i].append(k)
                    images, ram, times = z["frames"], z["ram"], z["ale_frame"]
                    flags = {
                        n: z[n] for n in ("life_loss", "relaunch", "launch", "dones")
                    }
                    acts, ticks = z["actions"], z["native_ticks"]
                    for i, starts in grouped.items():
                        lo, hi = map(int, offsets[i : i + 2])
                        seed = int(z["episode_seeds"][i])
                        obs, _ = env.env.reset(seed=seed)
                        capture = set()
                        for k in starts:
                            seed_frame = k - at - lo + 3
                            j = seed_frame + targets[k]
                            capture.update(range(j - 1, j + 2))
                            records[k] = dict(
                                episode=int(z["episode_ids"][i]),
                                episode_seed=seed,
                                episode_seed_frame=seed_frame,
                                episode_frame=j,
                                ale_frame=int(times[lo + j]),
                                flags={
                                    n: int(v[k - at - i : k - at - i + 35].sum())
                                    for n, v in flags.items()
                                },
                            )
                            assert not any(records[k]["flags"].values())
                            losses = np.flatnonzero(
                                flags["life_loss"][lo + j - i : hi - 1 - i]
                            )
                            records[k]["moves_to_next_life_loss"] = (
                                int(losses[0] + 1) if len(losses) else None
                            )
                        screens = {}
                        for j in range(max(capture) + 1):
                            if j:
                                pos = lo + j - 1 - i
                                for _ in range(int(ticks[pos])):
                                    obs, *_ = env.env.step(int(acts[pos]))
                            if j in capture:
                                assert np.array_equal(crop(obs), images[lo + j])
                                assert np.array_equal(env.ale.getRAM(), ram[lo + j])
                                assert env.ale.getEpisodeFrameNumber() == times[lo + j]
                                screens[j] = obs.copy()
                        for k in starts:
                            j = records[k]["episode_frame"]
                            records[k]["native_ball"] = [
                                int(ram[lo + j, 99]) - 49,
                                int(ram[lo + j, 101]) + 9,
                            ]
                            records[k]["screens"] = [
                                screens[n] for n in range(j - 1, j + 2)
                            ]
            at = stop
    finally:
        env.env.close()
    return records


def cause(sample, j, record):
    x, y = map(int, sample["ball"][j])
    im = sample["frames"][j]
    ball, px, w, _, _ = rgb_decode(im)
    if x + 2 <= 0 or x >= W:
        return (
            "Outside side crop",
            f"Both columns fall outside the stored crop at RAM x={x}",
        )
    if y == PADDLE_Y and ball is None:
        ram_x = int(sample["paddle"][j])
        assert (im[y : y + 2, x : x + 2] == RED).all()
        assert w >= 16 and px <= x and x + 2 <= px + w
        nx, ny = record["native_ball"]
        has_tip = ny == 188 and (record["screens"][1][188, nx : nx + 2] == RED).all()
        if ram_x <= x and x + 2 <= ram_x + 16:
            if has_tip:
                return (
                    "Paddle tip lost in crop",
                    "The isolated two-pixel tip lies on discarded native line 188",
                )
            return "Fully inside paddle", f"Uniform red paddle x={px}..{px + w - 1}"
        assert has_tip
        return (
            "Joined to paddle edge",
            f"A discarded tip on line 188 leaves one {w}-column red run",
        )
    if y == 32 and ball and ball[:2] == (x, y):
        assert (im[31, x : x + 2] == BRICK_COLORS[-1]).all()
        assert (im[32:34, x : x + 2] == RED).all()
        return "Brick seam anchor", "Blue row 31 touches the red body on rows 32–33"
    if ball is None and y > PADDLE_Y + 2:
        nx, ny = record["native_ball"]
        screen = record["screens"][1]
        native = screen[ny : ny + 4, nx : nx + 2]
        assert not native.any() and record["moves_to_next_life_loss"] == 4
        return (
            "Pre-loss blank",
            "The native ball box is black four decisions before the life loss",
        )
    raise ValueError((x, y, px, w, ball))


def save_sheets(rows, native):
    """Cyan brackets mark the RAM sprite; dotted yellow marks the crop at the left wall."""
    for first in range(0, len(rows), 10):
        group = rows[first : first + 10]
        sheet = Image.new("RGB", (960, 40 + len(group) * 77), "#151820")
        d = ImageDraw.Draw(sheet)
        d.text((7, 8), "Episode / start / move", fill="white")
        for b, title in enumerate(
            (
                "Native previous",
                "Native audited",
                "Stored input, audited",
                "Native next",
            )
        ):
            d.text((203 + b * 190, 8), title, fill="white")
        for n, row in enumerate(group):
            k = row["start"]
            r = native[k]
            x, y = r["native_ball"]
            left = max(0, min(160 - 44, x - 20))
            top = max(0, min(210 - 16, y - 6))
            ypos = 37 + n * 77
            d.text(
                (7, ypos + 6),
                f"Ep {row['episode']}  /  {k}  /  +{row['inspected_move']}",
                fill="white",
            )
            d.text((7, ypos + 24), row["cause"], fill="#b6d2eb")
            prev, frame, nxt = r["screens"]
            stored = np.full_like(frame, (48, 56, 68))
            enlarged = np.repeat(crop(frame), 2, axis=0)
            stored[Y0 : Y0 + enlarged.shape[0], X0 : X0 + W] = enlarged
            for b, screen in enumerate((prev, frame, stored, nxt)):
                xp = 203 + b * 190
                box = Image.fromarray(screen[top : top + 16, left : left + 44]).resize(
                    (176, 64), Image.Resampling.NEAREST
                )
                pen = ImageDraw.Draw(box)
                if left <= X0 < left + 44:
                    for v in range(0, 64, 6):
                        pen.point(((X0 - left) * 4 - 1, v), fill="yellow")
                if b in (1, 2):
                    mark_y = Y0 + 2 * row["ram_xy"][1] if b == 2 else y
                    pen.rectangle(
                        (
                            (x - left) * 4 - 1,
                            (mark_y - top) * 4 - 1,
                            (x - left + 2) * 4,
                            (mark_y - top + 4) * 4,
                        ),
                        outline="cyan",
                    )
                sheet.paste(box, (xp, ypos))
        sheet.save(
            EVIDENCE / f"native-failures-{first + 1:02d}-{first + len(group):02d}.png"
        )


def main():
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    old = read(BASE / "first-invalid.json")["cases"]
    targets = {
        int(k): v["simulator"]["first_invalid_move"]
        - int(v["simulator"]["reason"] == "previous frame ambiguous")
        for k, v in old.items()
        if v["simulator"]["first_invalid_move"] is not None
    }
    samples = clips(DATA, dict(horizon=32, cases={"rollout": list(targets)}))
    native = replay_native(targets)
    rows = []
    for k, h in sorted(targets.items()):
        rec = native[k]
        s = samples[k]
        cause_name, detail = cause(s, 3 + h, rec)
        dec = [rgb_decode(im) for im in s["frames"][3:]]
        invalid = next(
            (j for j in range(1, 33) if not physical(dec[j - 1], dec[j])), None
        )
        rows.append(
            dict(
                start=k,
                original_failure_move=old[str(k)]["simulator"]["first_invalid_move"],
                inspected_move=h,
                **{key: val for key, val in rec.items() if key != "screens"},
                ram_xy=s["ball"][3 + h].tolist(),
                cause=cause_name,
                evidence=detail,
                corrected_first_failure=invalid,
            )
        )
    save_sheets(rows, native)
    write_json(EVIDENCE / "simulator-failures.json", rows)
    print("Verified native replay for", len(rows), "original failures.")


if __name__ == "__main__":
    main()
