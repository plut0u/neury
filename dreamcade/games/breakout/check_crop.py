"""Inspect a short disposable pilot before large-scale collection."""

import argparse, json
from pathlib import Path
from PIL import Image, ImageDraw
import numpy as np
from neury.data import sha, write_json
from .codec import H, W, BRICK_Y, PADDLE_Y, rgb_decode, ram_decode
from .policy import HASH


def inspect(root, out, reviewed):
    m = json.loads((root / "manifest.json").read_text())
    assert m["policy_sha256"] == HASH
    out.mkdir(exist_ok=True, parents=True)
    n = 0
    parts = []
    for s in m["shards"]:
        with np.load(root / s["name"]) as z:
            for i, (f, r) in enumerate(zip(z["frames"], z["ram"])):
                xy, _, _ = ram_decode(r)
                b = rgb_decode(f)[0]
                if 3 <= xy[0] <= W - 5 and BRICK_Y + 21 <= xy[1] <= PADDLE_Y - 4:
                    assert b is not None and b == (*xy, 2, 2)
                    n += 1
                    if len(parts) < 8 and i % 33 == 0:
                        parts.append((f.copy(), xy))
    assert n >= 100 and len(parts) == 8
    im = Image.new("RGB", (4 * 288, 2 * 202), "#17242b")
    draw = ImageDraw.Draw(im)
    for i, (f, xy) in enumerate(parts):
        x = i % 4 * 288
        y = i // 4 * 202
        im.paste(
            Image.fromarray(f).resize((288, 176), Image.Resampling.NEAREST), (x, y + 22)
        )
        draw.text((x + 5, y + 3), f"Ball {xy}   2 x 2", fill="white")
    im.save(out / "crop-pilot.png")
    if reviewed:
        write_json(
            out / "crop-check.json",
            dict(
                shape=[H, W, 3],
                clear_frames_checked=n,
                clear_ball_min_wh=[2, 2],
                policy_sha256=HASH,
                pilot_manifest_sha256=sha(root / "manifest.json"),
                reviewed=True,
            ),
        )
    print(
        f"{n} clear balls exactly 2x2. View {out / 'crop-pilot.png'} before confirming."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=Path, default=Path("runs/breakout-prep/pilot"))
    p.add_argument("--out", type=Path, default=Path("runs/breakout-prep"))
    p.add_argument("--confirm-reviewed", action="store_true")
    a = p.parse_args()
    inspect(a.pilot, a.out, a.confirm_reviewed)
