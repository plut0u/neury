"""Local positive control. Can the denoiser overfit one real three-way Snake fork?"""

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import torch

from dreamcade.data import write_json
from dreamcade.evaluation import grid, locate
from dreamcade.game import Snake
from dreamcade.model import UNet, edm_loss, generate, pixels
from dreamcade.train import device_for, generator


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "mps", "auto"], default="mps")
    p.add_argument("--steps", type=int, default=4800)
    p.add_argument("--out", default="runs/action-control")
    args = p.parse_args()
    dev = device_for(args.device)
    if dev.type == "cuda":
        raise ValueError("this control is for local CPU or MPS")
    g = Snake(8, 421)
    g.body = [(3, 1), (4, 1), (5, 1)]
    g.direction, g.food = 0, (0, 7)
    history = [g.render()]
    for _ in range(3):
        history.append(g.step(1)[0])
    dests, imgs = [], []
    for action in (0, 1, 2):
        future = copy.deepcopy(g)
        im, done = future.step(action)
        assert not done
        imgs.append(im)
        dests.append(future.body[0])

    def tensor(xs):
        return (
            torch.from_numpy(np.stack(xs)).to(dev).permute(0, 3, 1, 2).float() / 127.5
            - 1
        )

    ctx = tensor(history)[None].expand(12, -1, -1, -1, -1)
    targets = tensor(imgs).repeat(4, 1, 1, 1)
    acts = torch.tensor([[1, 1, 1, a] for a in (0, 1, 2)] * 4, device=dev)
    torch.manual_seed(101)
    net = UNet([8, 16, 24]).to(dev)
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    rng = generator(dev, 102)
    result = []
    for step in range(1, args.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss = edm_loss(net, ctx, acts, targets, rng, 0.2)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            decay = min(0.95, step / (step + 9))
            torch._foreach_lerp_(
                list(ema.parameters()), list(net.parameters()), 1 - decay
            )
        if step % 300 == 0 or step == args.steps:
            test_rng = generator(dev, 371)
            # Four independent noises, each reused for all three outcomes.
            noise = torch.randn(
                (4, 3, 64, 64), device=dev, generator=test_rng
            ).repeat_interleave(3, 0)
            preds = [
                locate(grid(im, 8))
                for im in pixels(generate(ema, ctx, acts, initial=noise))
            ]
            correct = sum(x == dests[i % 3] for i, x in enumerate(preds))
            shuffled = sum(x == dests[(i + 1) % 3] for i, x in enumerate(preds))
            result.append(
                dict(step=step, correct=correct, shuffled_correct=shuffled, total=12)
            )
            print(json.dumps(result[-1]), flush=True)
            if correct >= 11 and shuffled <= 2:
                break
    out = Path(args.out)
    out.mkdir(exist_ok=True, parents=True)
    write_json(
        out / "control.json",
        {"description": "one memorized fork, not held-out gameplay", "rows": result},
    )


if __name__ == "__main__":
    main()
