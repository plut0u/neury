"""Replay a fixed checkpoint sample locally with the original test cases and noise."""

import argparse
from pathlib import Path

import numpy as np
import torch

from neury.data import sha, write_json
from neury.model import append_frame, generate, pixels
from neury.train import load

from .checkpoint_check import clips, ema_model, noise, noise_hashes, read
from .protocol import FRAME_SHAPE

BASE = Path("runs/breakout-final-baseline")
PLAN = Path("runs/breakout-final-plan/cases.json")
RENTAL = Path("runs/breakout-rental/20261207T022051Z")
OUT = Path("runs/breakout-audit/trend")


def checkpoints():
    index = sorted(read(RENTAL / "checkpoint-index.json"), key=lambda x: x["update"])
    return [
        row
        for i, row in enumerate(index, 1)
        if i == 1 or i % 20 == 0 or i > len(index) - 10
    ]


def batches(plan, samples, group):
    ids = plan["cases"][group]
    horizon = 32 if group == "rollout" else 1
    for i in range(0, len(ids), 8):
        keys = ids[i : i + 8]
        records = [samples[k] for k in keys]
        images = np.stack([r["frames"][:4] for r in records])
        ctx = (
            torch.from_numpy(images).to("mps").permute(0, 1, 4, 2, 3).float() / 127.5
            - 1
        )
        actions = np.stack([r["actions"][: horizon + 3] for r in records])
        draws = [noise(keys, h, torch.device("mps")) for h in range(horizon)]
        path = (
            BASE
            / "predictions"
            / (f"rollout-{i:04d}.npz" if horizon > 1 else "ordinary.npz")
        )
        sel = slice(None) if horizon > 1 else slice(i, i + len(keys))
        with np.load(path) as z:
            assert z["starts"][sel].tolist() == keys
            np.testing.assert_array_equal(z["actions"][sel], actions)
            hs = np.array([noise_hashes(d) for d in draws]).T
            np.testing.assert_array_equal(z["noise_sha256"][sel].reshape(hs.shape), hs)
        yield i, ctx, torch.tensor(actions, dtype=torch.long, device="mps"), draws


@torch.inference_mode()
def replay():
    OUT.mkdir(parents=True, exist_ok=True)
    plan = read(PLAN)
    source = read(BASE / "baseline.json")
    assert sha(PLAN) == source["case_sha256"]
    assert (
        plan["manifest"]
        == source["dataset"]
        == sha(Path("data/breakout/manifest.json"))
    )
    selection = checkpoints()
    write_json(
        OUT / "selection.json",
        {
            "case_sha256": sha(PLAN),
            "weights": "ema",
            "retries": 0,
            "steps": 3,
            "selection": "first, every twentieth in update order, and last ten",
            "checkpoints": selection,
        },
    )
    groups = ("ordinary", "rollout")
    samples = clips(
        Path("data/breakout"),
        dict(horizon=32, cases={k: plan["cases"][k] for k in groups}),
    )
    batch = {g: list(batches(plan, samples, g)) for g in groups}
    for entry in selection:
        folder = OUT / str(entry["update"])
        folder.mkdir(exist_ok=True)
        path = RENTAL / "checkpoints" / (entry["sha256"] + ".pt")
        assert sha(path) == entry["sha256"]
        identity = dict(
            checkpoint=entry["sha256"], update=entry["update"], case_sha256=sha(PLAN)
        )
        if (folder / "done.json").exists():
            assert read(folder / "done.json") == identity
            continue
        ck = load(path)
        assert ck["step"] == entry["update"] and ck["dataset"] == source["dataset"]
        net = ema_model(ck, "mps")
        for g in groups:
            horizon = 32 if g == "rollout" else 1
            out = np.lib.format.open_memmap(
                folder / (g + ".npy"),
                mode="w+",
                dtype=np.uint8,
                shape=(len(plan["cases"][g]), horizon, *FRAME_SHAPE),
            )
            for i, start, actions, draws in batch[g]:
                ctx = start
                for h, d in enumerate(draws):
                    nxt = generate(net, ctx, actions[:, h : h + 4], initial=d, steps=3)
                    out[i : i + len(start), h] = pixels(nxt)
                    ctx = append_frame(ctx, nxt)
            out.flush()
            del out
        write_json(folder / "done.json", identity)
        print("Saved", entry["update"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    parser.add_argument("--denoising-steps", type=int, choices=[3], required=True)
    parser.parse_args()
    replay()
