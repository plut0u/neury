"""Plot the horizon-specific paired populations from the completed persistence table."""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent / "evidence" / "editing"


def run():
    with (HERE / "persistence.csv").open() as f:
        rows = {
            (r["task"], r["arm"], int(r["h"])): r
            for r in csv.DictReader(f)
            if r["population"] == "paired"
        }
    fig, axes = plt.subplots(
        1, 3, figsize=(11.3, 3.9), sharey=True, layout="constrained"
    )
    groups = [
        (
            "paddle",
            [("internal-1", "One edit"), ("internal-1-corrected", "Action corrected")],
        ),
        ("brick", [("internal-1", "One edit"), ("internal-4", "Four edits")]),
        ("ball", [("internal-1", "One edit"), ("internal-2", "Two edits")]),
    ]
    for ax, (task, arms) in zip(axes, groups):
        horizons = [1, 4, 8] if task == "ball" else [1, 4, 8, 16, 32]
        pos = np.arange(len(horizons))
        for (arm, label), color, mark, style in zip(
            [("raw", "Unedited"), *arms],
            ["#526176", "#157596", "#a74a32"],
            ["o", "s", "^"],
            ["--", "-", "-"],
        ):
            rr = [rows[task, arm, h] for h in horizons]
            y = [
                100 * int(r["hits"]) / int(r["n"]) if int(r["n"]) else np.nan
                for r in rr
            ]
            ax.plot(pos, y, style, marker=mark, ms=5, color=color, label=label)
        ax.set_title(task.capitalize(), loc="left", fontweight="bold")
        ax.set_xticks(pos, [f"+{h}\n({rows[task, 'raw', h]['n']})" for h in horizons])
        ax.set_ylim(-4, 105)
        ax.set_xlabel("Free moves (eligible clips)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", lw=0.65, color="#dce1e4")
        ax.legend(
            loc="center left"
            if task == "paddle"
            else ("center right" if task == "brick" else "upper right"),
            frameon=False,
            ncol=1,
            fontsize=8,
        )
    axes[0].set_ylabel("Counterfactual target hits (%)")
    fig.suptitle("Breakout persistence after release", fontsize=15)
    fig.savefig(HERE / "persistence-summary.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    run()
