"""Summarize the archived-checkpoint panel. Matplotlib is only needed for the figure."""

import csv
import json
from pathlib import Path

import numpy as np

TREND = Path("runs/breakout-audit/trend")
PLAN = Path("runs/breakout-final-plan")
EVIDENCE = Path(__file__).parent / "evidence" / "audit"


def read(path):
    return json.loads(path.read_text())


def panel_contrast(case_changes, episodes, draws):
    # Re-sample whole episodes. Each bootstrap replicate retains the case-weighted estimand.
    counts = np.bincount(episodes)
    totals = np.bincount(episodes, weights=case_changes)
    delta = 100 * float(case_changes.mean())
    boot = 100 * (draws @ totals) / (draws @ counts)
    return {
        "delta_pp": delta,
        "ci95_pp": np.quantile(boot, [0.025, 0.975]).tolist(),
        "upper95_pp": float(np.quantile(boot, 0.95)),
    }


def plot(updates, series, corrected):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 2, figsize=(10.6, 5.7), width_ratios=[1.65, 1], layout="constrained"
    )
    colors = ["#1a6b8a", "#b05235"]
    sim = [
        100 * corrected["ordinary"]["simulator"]["ball_accuracy"],
        100 * corrected["simulator"]["32"]["valid"] / 96,
    ]
    for row, (label, Y) in enumerate(
        zip(("Next-ball accuracy (%)", "32-move validity (%)"), series)
    ):
        perc = 100 * Y.mean(axis=1)
        for j, ix in enumerate([slice(None), slice(-10, None)]):
            ax = axes[row, j]
            x, y = updates[ix] / 1000, perc[ix]
            ax.plot(x, y, marker="o", ms=4, lw=1.6, color=colors[row])
            if j == 0:
                ax.set_ylim(-3, 104)
                ax.axhline(sim[row], ls="--", color="#606b77", lw=1)
                ax.text(
                    0.03,
                    sim[row] / 107 - 0.025,
                    "Simulator RGB",
                    transform=ax.transAxes,
                    color="#48525c",
                    fontsize=8,
                    bbox=dict(facecolor="white", edgecolor="none", pad=1),
                )
                ax.set_ylabel(label)
            else:
                pad = 1.5 if row == 0 else 3
                ax.set_ylim(
                    max(0, np.floor(y.min() - pad)), min(101, np.ceil(y.max() + pad))
                )
                ax.set_xticks([236, 238, 240, 242, 244])
            ax.grid(axis="y", color="#d8dce0", lw=0.65)
            ax.spines[["top", "right"]].set_visible(False)
            if row == 1:
                ax.set_xlabel("Optimizer updates (thousands)")
    axes[0, 0].set_title("Full training run", loc="left")
    axes[0, 1].set_title("Final 10 checkpoints · expanded axes", loc="left")
    fig.suptitle("Breakout on fixed ordinary-play cases", fontsize=15)
    fig.savefig(EVIDENCE / "checkpoint-trend.png", dpi=160)
    plt.close(fig)


def main():
    selection = read(TREND / "selection.json")
    rows = [
        read(TREND / str(c["update"]) / "score.json") for c in selection["checkpoints"]
    ]
    for row, source in zip(rows, selection["checkpoints"]):
        assert (
            source["sha256"] == row["checkpoint"]
            and row["case_sha256"] == selection["case_sha256"]
        )
    updates = np.asarray([r["update"] for r in rows])
    series = [
        np.array([r[k] for r in rows], dtype=np.int8) for k in ("ball_hits", "valid_32")
    ]
    plan = read(PLAN / "cases.json")
    corrected = read(EVIDENCE / "corrected-baseline.json")
    assert series[0][-1].sum() == corrected["ordinary"]["model"]["counts"]["ball"]
    assert series[1][-1].sum() == corrected["model"]["32"]["valid"]
    ids = [np.array(plan["cases"][k]) for k in ("ordinary", "rollout")]
    with np.load(PLAN / "region-index.npz") as idx:
        case_ep = dict(zip(idx["start"].tolist(), idx["episode"].tolist()))
    ep = [np.array([case_ep[k] for k in ks]) for ks in ids]
    unique = np.unique(ep[0])
    assert np.array_equal(unique, np.unique(ep[1]))
    w = np.random.default_rng(604).multinomial(
        len(unique), np.full(len(unique), 1 / len(unique)), size=10000
    )
    broad = int(np.argmin(abs(updates - 0.75 * updates[-1])))
    t = updates[-10:].astype(float)
    t -= t.mean()
    changes = {}
    for metric, Y, e in zip(("ball_accuracy", "valid_32"), series, ep):
        d = {
            "first5_to_last5": Y[-5:].mean(0) - Y[-10:-5].mean(0),
            "first_to_last_of_ten": Y[-1] - Y[-10],
            "late_quarter_to_final10_mean": Y[-10:].mean(0) - Y[broad],
            "late_slope_pp_per_10k": 10000 * (t @ Y[-10:]) / (t @ t),
        }
        changes[metric] = {
            key: panel_contrast(value, np.searchsorted(unique, e), w)
            for key, value in d.items()
        }
    with (EVIDENCE / "checkpoint-trend.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(
            [
                "update",
                "ball_hits",
                "ball_n",
                "valid_32",
                "rollout_n",
                "checkpoint_sha256",
            ]
        )
        for i, row in enumerate(rows):
            out.writerow(
                [
                    row["update"],
                    series[0][i].sum(),
                    len(ids[0]),
                    series[1][i].sum(),
                    len(ids[1]),
                    row["checkpoint"],
                ]
            )
    np.savez_compressed(
        EVIDENCE / "trend-pairing.npz",
        updates=updates,
        ball_starts=ids[0],
        ball_episodes=ep[0],
        rollout_starts=ids[1],
        rollout_episodes=ep[1],
        ball_hits=series[0],
        valid_32=series[1],
    )
    summary = {
        "case_sha256": selection["case_sha256"],
        "bootstrap_seed": 604,
        "episode_clusters": len(unique),
        "bootstrap_replicates": 10000,
        "late_quarter_anchor": int(updates[broad]),
        "final_ten": updates[-10:].tolist(),
        "contrasts": changes,
    }
    (EVIDENCE / "trend-contrasts.json").write_text(json.dumps(summary, indent=2) + "\n")
    lines = [
        "# Archived Breakout checkpoints",
        "",
        "Every row uses the same 1,024 ordinary one-step cases and 96 ordinary 32-move tapes from 18 test episodes. The final EMA checkpoint stays fixed. Earlier checkpoints are retrospective comparisons. Three Euler steps, zero retries, initial seed frames, requested actions and per-case noise are shared. The regenerated final RGB arrays matched the archived frames byte for byte.",
        "",
        "![One-step and 32-move outcomes](checkpoint-trend.png)",
        "",
        "| Update | Ball hits / 1,024 | Ball accuracy | Valid clips / 96 | 32-move validity |",
        "|---:|---:|---:|---:|---:|",
    ]
    for i, u in enumerate(updates):
        ball, valid = (v[i] for v in series)
        lines.append(
            f"| {u:,} | {ball.sum()} | {100 * ball.mean():.2f}% | {valid.sum()} | {100 * valid.mean():.2f}% |"
        )
    lines += [
        "",
        "## Paired late-training comparisons",
        "",
        "The table gives percentage-point differences and two-sided 95% episode-bootstrap intervals. The final ten cover updates 236,000–244,768, about 6 min 55 s of the rental. The broader comparison begins about 53 min before the final save. Intervals reflect variation across the sampled episodes at fixed noise. One training run provides no between-run uncertainty estimate.",
        "",
        "| Comparison | Next-ball accuracy | 32-move validity |",
        "|---|---:|---:|",
    ]
    comparisons = [
        ("Update 177,000 to final-ten mean", "late_quarter_to_final10_mean"),
        ("First-five mean to last-five mean within final ten", "first5_to_last5"),
        ("First to last checkpoint within final ten", "first_to_last_of_ten"),
        (
            "Local linear slope over final ten, points per 10k updates",
            "late_slope_pp_per_10k",
        ),
    ]
    for label, key in comparisons:
        cells = []
        for metric in ("ball_accuracy", "valid_32"):
            contrast = changes[metric][key]
            lo, hi = contrast["ci95_pp"]
            cells.append(f"{contrast['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} |")
    lines += [
        "",
        "[CSV and checkpoint hashes](checkpoint-trend.csv) · [Case IDs and paired binary scores](trend-pairing.npz) · [Bootstrap contrasts](trend-contrasts.json).",
        "",
        "## Reproduction",
        "",
        "From the repo root, run the replay and scorer in order, followed by the optional chart/report step. The replay verifies each checkpoint and the stored case, action and noise identities.",
        "",
        "```bash",
        ".venv/bin/python -m dreamcade.games.breakout.checkpoint_trend --respawn-retries 0 --denoising-steps 3",
        ".venv/bin/python -m dreamcade.games.breakout.audit_scores trend --respawn-retries 0 --denoising-steps 3",
        "uv run --no-project --with matplotlib python -m dreamcade.games.breakout.trend_report",
        "```",
        "",
    ]
    (EVIDENCE / "checkpoint-trend.md").write_text("\n".join(lines))
    plot(updates, series, corrected)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
