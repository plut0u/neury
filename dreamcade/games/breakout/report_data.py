"""Write measured milestone results and verify original GIF pixels before delivery."""

import json, shutil
from pathlib import Path
from collections import Counter
import numpy as np
from PIL import Image
from neury.data import sha, write_json
from neury.train import load
from .codec import ram_decode, rgb_decode, BRICK_Y

E = Path(__file__).resolve().parent / "evidence"


def read(p):
    return json.loads(Path(p).read_text())


def pct(num, den):
    return f"{100 * num / den:.2f}%"


def match(num, den):
    return f"{num:,}/{den:,} ({pct(num, den)})"


def challenge(root):
    meta = read(root / "challenge.json")
    if not meta["selected"]:
        return dict(screened=meta["screened"], selected=False)
    sel = meta["selected"]
    counts = Counter()
    with np.load(root / "challenge.npz") as z:
        for f, r in zip(z["frames"], z["ram"]):
            xy, p, b = ram_decode(r)
            ball, x, _, bits, _ = rgb_decode(f)
            visible = xy != (-1, -1)
            near = (
                visible
                and ball is not None
                and abs(xy[0] - ball[0]) <= 2
                and abs(xy[1] - ball[1]) <= 1
            )
            upper = visible and xy[1] < BRICK_Y
            counts.update(
                dict(
                    total=1,
                    visible=int(visible),
                    near=int(near),
                    upper=int(upper),
                    upper_near=int(upper and near),
                    brick=int(np.array_equal(b, bits)),
                    paddle=int(x == p),
                )
            )
    return dict(
        screened=meta["screened"],
        selected=True,
        seed=sel["seed"],
        score=sel["score"],
        min_remaining=sel["min_remaining"],
        counts=counts,
    )


def run():
    dataset = Path("data/breakout")
    inspection = Path("runs/breakout-inspection")
    m = read(dataset / "manifest.json")
    r = read(inspection / "inspection.json")
    assert r["data_sha256"] == sha(dataset / "manifest.json")
    E.mkdir(parents=True, exist_ok=True)
    clips = {g["episode"] for g in r["gifs"]}
    verified = 0
    for s in m["shards"]:
        with np.load(dataset / s["name"]) as z:
            ids = z["episode_ids"].tolist()
            if not set(ids) & clips:
                continue
            frames = z["frames"]
            ofs = z["offsets"]
            for f in r["gifs"]:
                if f["episode"] not in ids:
                    continue
                begin = ofs[ids.index(f["episode"])] + f["first_frame"]
                assert sha(inspection / f["file"]) == f["sha256"]
                with Image.open(inspection / f["file"]) as im:
                    assert im.n_frames == f["frames"]
                    for i in range(im.n_frames):
                        im.seek(i)
                        field = im.convert("RGB").crop((0, 26, 432, 290))
                        assert np.array_equal(
                            np.asarray(field),
                            np.repeat(np.repeat(frames[begin + i], 3, 0), 3, 1),
                        )
                        verified += 1
                shutil.copyfile(inspection / f["file"], E / f["file"])
    c = challenge(Path("runs/breakout-challenge"))
    v = challenge(Path("runs/breakout-challenge-confirm"))
    bench = read("runs/breakout-bench/benchmark.json")
    smoke = load("runs/breakout-smoke/latest.pt")
    assert smoke["step"] == 12 and smoke["dataset"] == r["data_sha256"]
    for fn in (
        "inspection.json",
        "episode-splits.json",
        "episodes.csv",
        "replay-inspection.png",
    ):
        shutil.copyfile(inspection / fn, E / fn)
    shutil.copyfile("runs/breakout-prep/crop-pilot.png", E / "crop-pilot.png")
    if v["selected"]:
        shutil.copyfile(
            "runs/breakout-challenge-confirm/late-challenge.gif",
            E / "independent-late-game.gif",
        )
    write_json(
        E / "local-checks.json",
        dict(
            numeric_crop_check=read("runs/breakout-prep/crop-check.json"),
            benchmark=bench,
            smoke_step=smoke["step"],
            verified_gif_frames=verified,
            calibration_challenge=c,
            independent_challenge=v,
            rom=m["rom_sha256"],
            policy=m["policy_sha256"],
            manifest=r["data_sha256"],
        ),
    )
    upper = read("runs/breakout-challenge-confirm/upper.json")
    write_json(
        E / "late-screen.json",
        dict(used_for_decoder_diagnosis=c, independent_screen=v, upper_audit=upper),
    )
    q = r["labels"]["all"]
    cl = r["labels"]["clear_field"]
    tr = r["transitions"]
    ct = r["counts"]
    sc = r["returns"]
    bi = r["bricks_removed"]
    length = r["episode_length"]
    imgs = "dreamcade/games/breakout/evidence"
    p = Path("RESULTS_BREAKOUT.md")
    prefix = p.read_text().split("\n## Local data inspection")[0].rstrip()
    lines = [
        "",
        "## Local data inspection",
        "",
        f"Collected **{r['frames']:,} observations**, {tr:,} transitions and **{r['episodes']} complete games** in {r['shards']} compressed NPZ shards ({r['shard_bytes'] / 2**20:.1f} MiB). The collection finished all active episodes at the target. No model-generated frames are in the dataset.",
        "",
        f"The pretrained [CleanRL DQN](https://huggingface.co/{m['policy']}/tree/{m['policy_revision']}) was run locally. Its weight SHA-256 is `{m['policy_sha256']}`. [Gymnasium/ALE Breakout](https://ale.farama.org/environments/breakout/) used four native ticks per requested action, sticky probability zero, and all four minimal actions. {ct['random_branch']:,}/{tr:,} decisions used the uniform random branch ({pct(ct['random_branch'], tr)}). The greedy branch includes {ct['serve_helper']:,} explicit FIRE serves; the random branch remains active at serve time.",
        "",
        "| Requested action | Count | Share | Uniform-branch count |",
        "|---|---:|---:|---:|",
    ]
    for act, n in r["actions"].items():
        lines.append(f"| {act} | {n:,} | {pct(n, tr)} | {r['random_actions'][act]:,} |")
    lines += [
        "",
        f"Game length in decisions (min / median / p95 / max): {length['min']:.0f} / {length['p50']:.0f} / {length['p95']:.1f} / {length['max']:.0f}. Median score {sc['p50']:.0f}, mean {sc['mean']:.2f}, maximum {sc['max']:.0f}. The recordings span {r['native_frames']:,} native ticks. All {ct['terminated']} episodes reached the actual game terminal; {ct['truncated']} timed out. Recorded {ct['life_loss']:,} life losses and {ct['relaunch']:,} post-life relaunches. Initial serves bring the total launches to {ct['launch']:,}. These transition flags can co-occur during a four-tick repeat.",
        "",
        f"Full-episode split: {r['splits']['train']} train, {r['splits']['val']} validation, {r['splits']['test']} test. The event index contains {ct['clean_windows']:,} event-free nonterminal windows across all wall regions and {ct['event_windows']:,} windows containing loss/launch. Three held-out games ({', '.join(map(str, r['reproduced_games']))}) reproduced their stored RGB, RAM, terminal flags and launch/loss tags from reset seed and actions. Every shard checksum and all episode boundaries passed.",
        "",
        f"**Depth limitation.** Up to {bi['max']:.0f}/108 bricks were removed. {r['episodes_at_least_removed']['54']} games removed at least half the wall, {r['hit_top_row']} hit a top-row brick and {r['above_wall']} had the ball above the wall. None of the half-depleted games was in the standard test split, and no wall refill was observed. The fixed split was kept intact. The independent challenge below cannot establish ordinary gameplay frequencies.",
        "",
        f"![Held-out simulator replay]({imgs}/replay.gif)",
        "",
        f"[Life loss and relaunch]({imgs}/life-loss-and-relaunch.gif) · [Full-game terminal]({imgs}/terminal.gif) · [Most depleted held-out wall]({imgs}/depleted-wall.gif). The enlarged game area in all {verified} GIF frames was checked pixel-for-pixel against its source shard.",
        "",
        "### RAM against RGB",
        "",
        "The crop preserves all 144 playfield columns and samples every second native scanline, giving **144×88 RGB**. Fully exposed native 2×4 balls become 2×2; there is no RAM-assisted enlargement, temporal max pooling or repainting in the model data. Walls, bricks and paddles can conceal part or all of a native sprite. The original RAM bytes remain available at these boundaries.",
        "",
        "| Pixel-only measurement | Held-out result |",
        "|---|---:|",
        f"| Exact ball top-left, RAM-present frames | {match(q['exact_present'], q['ram_present'])} |",
        f"| Unique ball within ±2 x and ±1 stored y | {match(q['near_present'], q['ram_present'])} |",
        f"| RAM-absent frames correctly decoded absent | {match(q['absent_correct'], q['frames'] - q['ram_present'])} |",
        f"| Exact 2×2 ball and exact location in the unobstructed field | {match(cl['ball_2x2'], cl['frames'])} |",
        f"| Exact paddle left edge | {match(q['paddle_exact'], q['frames'])} |",
        f"| Paddle within ±2 x | {match(q['paddle_near'], q['frames'])} |",
        f"| All 108 brick states exactly correct | {match(q['bricks_exact'], q['frames'])} |",
        f"| Individual brick removals | {q['removed_tp']} correct, {q['removed_fp']} spurious, {q['removed_fn']} missed |",
        "",
        f"Ground truth uses [AtariARI RAM annotations](https://github.com/mila-iqia/atari-representation-learning/blob/a06f52ca3bfafbd8a805254e10ea8f159251a0b4/atariari/benchmark/ram_annotations.py) plus the [full brick wiring and native coordinate offsets](https://github.com/k4ntz/OC_Atari/blob/99c874675df6b76a33a80b57776c123fbcd051af/ocatari/ram/breakout.py). The RGB-only decoder has no RAM input. In the crop pilot, {read('runs/breakout-prep/crop-check.json')['clear_frames_checked']:,} clearly exposed balls matched RAM at exactly 2×2 before full collection. [Crop check]({imgs}/crop-pilot.png).",
        "",
        f"The first evaluation-only depleted-wall game revealed a gray ball above the bricks. The initial RGB decoder missed it. Restricting the gray-wall exclusion to the actual ceiling raised that game's ball coordinate matches from 1,494 to {c['counts']['near']:,} of {c['counts']['visible']:,}. This game was used to diagnose the issue and is not the independent confirmation.",
    ]
    if v["selected"]:
        x = v["counts"]
        lines += [
            "",
            f"A fresh evaluation-only seed stream was screened for ≥54 cleared bricks, a top-row hit and ≥16 above-wall frames. The first qualifying game (seed {v['seed']}, {v['screened']} games screened in batches of eight) scored {v['score']} and reached {v['min_remaining']}/108 bricks remaining. With the decoder frozen, ball location was within tolerance on {match(x['near'], x['visible'])} RAM-present frames and {match(x['upper_near'], x['upper'])} above-wall frames. Exact brick boards: {match(x['brick'], x['total'])}. [Independent late-game clip]({imgs}/independent-late-game.gif). Both challenge streams are excluded from training and the standard test split.",
        ]
    else:
        lines += [
            "",
            f"No second qualifying game was found in {v['screened']} fresh games. Independent late-stage accuracy remains unverified.",
        ]
    if not v["selected"]:
        lines += [
            "",
            f"All {len(upper['games'])} top-row-hit games in that independent stream were also replayed. They contained {upper['above']} RAM-present above-wall observations. The gray-ball correction therefore remains supported by the original diagnostic game and a synthetic unit test, with no new above-wall observations in the confirmation sample. See the [screening record]({imgs}/late-screen.json).",
        ]
    lines += [
        "",
        "### Local pipeline check and GPU budget",
        "",
        f"The tiny history-conditioned model completed 12 MPS optimizer updates, saving and resuming at update 6. This proves the loop runs. The unchanged production widths 32/64/96 ({bench['parameters']:,} parameters) achieved **{bench['fps']:.2f} moves/sec** across {bench['moves']} warmed-up batch-one moves, three sampler evaluations and Cocoa rendering. Median {bench['median_ms']:.2f} ms; p95 {bench['p95_ms']:.2f} ms. Speed used untrained weights; it does not measure Breakout fidelity.",
        "",
        "The proposed H100 allowance is a 15-minute resumable pilot, up to 180 further training minutes, and 30 minutes of overhead. Estimated GPU charges are **$10.09 Community or $16.46 Secure**, plus storage. The proposed four-hour rental ceiling is $10.76/$17.56 in GPU charges at the listed rates, below the $25 chapter budget. Community with a public IP is preferred. Secure is approved up to $4.39/hr when the four-hour estimate including storage is under $18.",
        "",
        f"[Data schema and reproduction](dreamcade/games/breakout/README.md) · [Inspection counts and event strata]({imgs}/inspection.json) · [Episode scores]({imgs}/episodes.csv) · [RunPod runbook](dreamcade/games/breakout/RUNPOD.md). Dataset manifest SHA-256: `{r['data_sha256']}`.",
        "",
    ]
    p.write_text(prefix + "\n" + "\n".join(lines))
    print("Verified", verified, "replay frames and wrote", p)


if __name__ == "__main__":
    run()
