"""Render the measured probe scores and one held-out score map per event stratum."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

INK = "#152a3b"
MUTED = "#455c6a"
LIGHT = "#f6f8f6"
STOPS = np.array(
    [
        [35, 25, 71],
        [54, 66, 121],
        [37, 108, 134],
        [31, 149, 137],
        [92, 182, 108],
        [181, 213, 90],
        [246, 231, 119],
    ]
)


def colour(v):
    p = np.clip(v, 0, 1) * (len(STOPS) - 1)
    i = min(int(p), len(STOPS) - 2)
    return tuple(np.rint((1 - (p - i)) * STOPS[i] + (p - i) * STOPS[i + 1]).astype(int))


def font(sz, bold=False):
    for f in (
        ("Arial Bold.ttf" if bold else "Arial.ttf"),
        ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
    ):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default(size=sz)


def label(d, xy, t, sz=17, fill=INK, bold=False, anchor=None):
    d.text(xy, str(t), font=font(sz, bold), fill=fill, anchor=anchor)


def heatmaps(result, out, file, title, subtitle, panels, cols, foot):
    wcol = 238
    rows = (len(panels) + cols - 1) // cols
    rowh = 272
    W = max(848, 164 + cols * wcol)
    H = 128 + rowh * rows + 91
    im = Image.new("RGB", (W, H), LIGHT)
    d = ImageDraw.Draw(im)
    label(
        d,
        (30, 18),
        "NEURY   /   FROZEN EMA   /   3 EULER STEPS   /   0 RETRIES",
        14,
        MUTED,
        True,
    )
    label(d, (30, 46), title, 32, INK, True)
    label(d, (30, 94), subtitle, 16, MUTED)
    names = [
        "Input conv",
        "Encoder 64²",
        "Encoder 32²",
        "Middle 16²",
        "Decoder 32²",
        "Decoder 64²",
    ]
    for num, (kind, target, heading) in enumerate(panels):
        row, col = divmod(num, cols)
        x = 149 + col * wcol
        y = 128 + row * rowh
        cw = 70
        ch = 31
        label(d, (x, y), heading, 19, INK, True)
        for t in range(3):
            label(
                d, (x + (t + 0.5) * cw, y + 44), f"Step {t + 1}", 15, MUTED, anchor="mm"
            )
        for i, block in enumerate(result["blocks"]):
            yy = y + 63 + i * ch
            if col == 0:
                label(d, (135, yy + ch / 2), names[i], 16, INK, anchor="rm")
            for t in range(3):
                key = f"{block}.{t + 1}"
                if kind.startswith("legal_"):
                    v = result["food_alignment"]["target"]["blocks"][key][kind[6:]]
                else:
                    v = result["metrics"][kind][key][target]
                rgb = colour(v)
                xx = x + t * cw
                d.rectangle((xx, yy, xx + cw - 2, yy + ch - 2), fill=rgb)
                fg = "white" if np.dot(rgb, [0.299, 0.587, 0.114]) < 126 else "#142634"
                label(
                    d,
                    (xx + (cw - 2) / 2, yy + (ch - 2) / 2),
                    f"{100 * v:.1f}",
                    15,
                    fg,
                    anchor="mm",
                )
    y = 128 + rows * rowh
    for i in range(160):
        d.line((31 + i, y + 9, 31 + i, y + 20), fill=colour(i / 159))
    label(d, (30, y + 26), "0%", 12, MUTED)
    label(d, (191, y + 26), "100%", 12, MUTED, anchor="rt")
    label(d, (218, y + 6), "Cell values are held-out scores (%)", 16, INK, True)
    label(d, (30, y + 54), foot, 14, MUTED)
    im.save(out / file)


def plot(root):
    r = json.loads((root / "probe-results.json").read_text())
    m = r["sampled"]
    heatmaps(
        r,
        root,
        "clean-heatmaps.png",
        "What can a linear probe read from each layer?",
        f"Clean test windows (n = {m['clean']:,}). Train and test episodes are disjoint.",
        [
            ("clean", i, title)
            for i, title in enumerate(
                ["Current head", "Next head", "Next food", "Next body · IoU"]
            )
        ],
        4,
        "Head and food use exact top-1 cell accuracy on an 8×8 board. Body uses board-cell IoU.",
    )
    heatmaps(
        r,
        root,
        "pickup-heatmaps.png",
        "How does a pickup change the readout?",
        "The same clean-trained probes are scored on three held-out groups. Columns group windows by pickup timing.",
        [
            (kind, i, h)
            for i, t in [(1, "Head"), (2, "Food")]
            for kind, g in [
                ("clean", "clean"),
                ("context_only", "context pickup"),
                ("target", "target pickup"),
            ]
            for h in [f"{t} · {g}"]
        ],
        3,
        "A target pickup creates a random new food location. Uniform board-cell chance is 1.56%.",
    )
    n = r["food_alignment"]["target"]["legal"]
    heatmaps(
        r,
        root,
        "sampled-food-heatmaps.png",
        "Which food location is readable?",
        f"Target pickups with one legal model food cell (n = {n}). Same probe and same windows in both panels.",
        [
            ("legal_simulator", 2, "Simulator food"),
            ("legal_model", 2, "Model-sampled food"),
        ],
        2,
        "Top-1 accuracy. The simulator and model make independent random draws.",
    )
    W, H = 1130, 685
    im = Image.new("RGB", (W, H), LIGHT)
    d = ImageDraw.Draw(im)
    label(d, (27, 20), "NEURY   /   HELD-OUT EXAMPLES", 14, MUTED, True)
    label(
        d, (27, 50), "Where does the readout put the next head and food?", 32, INK, True
    )
    label(
        d,
        (27, 97),
        "First seeded test draw per group. White outline = simulator target. Pink dot = highest probe score.",
        17,
        MUTED,
    )
    for j, title in enumerate(
        [
            "Last context frame",
            "Simulator next frame",
            "Next-head probe",
            "Next-food probe",
        ]
    ):
        label(d, (236 + 214 * j, 141), title, 17, INK, True)
    for i, (kind, title) in enumerate(
        [
            ("clean", "No pickup"),
            ("context_only", "Context pickup"),
            ("target", "Target pickup"),
        ]
    ):
        with np.load(root / f"example-{kind}.npz") as z:
            y = 180 + i * 151
            label(d, (27, y + 32), title, 20, INK, True)
            label(d, (27, y + 65), f"Window {int(z['start']):,}", 14, MUTED)
            for j, k in enumerate(["context", "target"]):
                im.paste(
                    Image.fromarray(z[k]).resize((128, 128), Image.Resampling.NEAREST),
                    (236 + 214 * j, y),
                )
            for j, which in enumerate([1, 2]):
                x = 236 + 214 * (j + 2)
                scores = z["scores"][which].reshape(8, 8)
                # Local contrast for location; quantitative, consistently scaled values are in the other figures.
                scaled = (scores - scores.min()) / max(float(np.ptp(scores)), 1e-9)
                for rr in range(8):
                    for cc in range(8):
                        d.rectangle(
                            (
                                x + 16 * cc,
                                y + 16 * rr,
                                x + 16 * cc + 14,
                                y + 16 * rr + 14,
                            ),
                            fill=colour(scaled[rr, cc]),
                        )
                rr, cc = np.unravel_index(z["truth"][which].argmax(), (8, 8))
                d.rectangle(
                    (x + 16 * cc, y + 16 * rr, x + 16 * cc + 15, y + 16 * rr + 15),
                    outline="white",
                    width=3,
                )
                rr, cc = np.unravel_index(scores.argmax(), (8, 8))
                d.ellipse(
                    (
                        x + 16 * cc + 5,
                        y + 16 * rr + 5,
                        x + 16 * cc + 10,
                        y + 16 * rr + 10,
                    ),
                    fill="#f83a85",
                    outline="#251a36",
                )
    label(
        d,
        (27, 647),
        "Each spatial heatmap is scaled to its own score range. Layers were selected using clean validation data.",
        15,
        MUTED,
    )
    im.save(root / "spatial-examples.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    plot(p.parse_args().output)
