"""Rectangular Breakout replay for the shared neury trainer and Euler sampler."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch
from neury.data import Replay, sha, write_json
from neury.model import UNet, generate, pixels, append_frame
from neury.train import config, train, device_for, generator, sync, load
from neury.pilot import h100, ram_check
from .protocol import FRAME_SHAPE, ACTIONS, split_ids

HERE = Path(__file__).resolve().parent


class BreakoutReplay(Replay):
    """Reuse Replay.window/sample with the real frame geometry and action vocabulary."""

    def __init__(self, path, device, small=False):
        self.path = Path(path)
        p = self.path / "manifest.json"
        self.m = m = json.loads(p.read_text())
        self.identity = sha(p)
        self.device = d = torch.device(device)
        if (
            m["game"] != "breakout"
            or m["version"] != 1
            or tuple(m["frame_shape"]) != FRAME_SHAPE
            or tuple(m["actions"]) != ACTIONS
        ):
            raise ValueError("incompatible Breakout manifest")
        # Shared Trainer saves this legacy Snake metadata field. Breakout has no square board.
        m["board_size"] = None
        if not small and d.type != "cuda":
            raise ValueError("full replay requires CUDA; use the local smoke subset")
        desc = []
        episodes = []
        for sh in m["shards"]:
            with np.load(self.path / sh["name"]) as z:
                off = z["offsets"]
                ids = z["episode_ids"]
            desc.append((sh, off, ids))
            episodes.extend((int(i), int(n)) for i, n in zip(ids, np.diff(off)))
        splits = split_ids(episodes)
        if small:
            splits = {
                name: ids[:2] if name == "train" else ids[:1]
                for name, ids in splits.items()
            }
        choose = {i: name for name, ids in splits.items() for i in ids}
        n = sum(n for i, n in episodes if i in choose)
        if not small and n != m["frames"]:
            raise ValueError("unexpected short or missing episodes")
        h, w, ch = FRAME_SHAPE
        self.frames = torch.empty((n, ch, h, w), device=d, dtype=torch.uint8)
        self.actions = torch.full((n,), -1, device=d, dtype=torch.long)
        self.dones = torch.zeros(n, device=d, dtype=torch.bool)
        self.episodes = {k: [] for k in splits}
        bounds = []
        at = 0
        for sh, off, ids in desc:
            if not any(int(i) in choose for i in ids):
                continue
            sp = self.path / sh["name"]
            if sha(sp) != sh["sha256"]:
                raise ValueError(f"corrupt {sp}")
            with np.load(sp) as z:
                fr, ac, done = z["frames"], z["actions"], z["dones"]
            for j, (lo, hi) in enumerate(zip(off[:-1], off[1:])):
                eid = int(ids[j])
                if eid not in choose:
                    continue
                end = at + int(hi - lo)
                sl = slice(lo - j, hi - j - 1)
                if not done[sl][-1] or done[sl][:-1].any() or (ac[sl] >= 4).any():
                    raise ValueError("bad episode boundary")
                self.frames[at:end].copy_(
                    torch.from_numpy(fr[lo:hi]).permute(0, 3, 1, 2)
                )
                self.actions[at : end - 1].copy_(torch.from_numpy(ac[sl]))
                self.dones[at : end - 1].copy_(torch.from_numpy(done[sl]))
                self.episodes[choose[eid]].append((at, end))
                bounds.append((at, end))
                at = end
        assert at == n
        self.offsets = torch.tensor(bounds, device=d)
        self.steps = torch.arange(4, device=d)
        self.splits = {
            name: torch.tensor(
                np.concatenate([np.arange(a, b - 4) for a, b in spans]), device=d
            )
            for name, spans in self.episodes.items()
        }


@torch.inference_mode()
def benchmark(r, cfg, moves, out):
    import pygame as pg

    pg.display.init()
    pg.font.init()
    try:
        net = UNet.from_config(cfg).to(r.device).eval()
        win = pg.display.set_mode((432, 290))
        pg.display.set_caption("neury · Breakout speed check")
        font = pg.font.Font(None, 22)
        start = r.splits["test"][0:1]
        ctx, act, _ = r.window(start)
        rng = generator(r.device, 820)
        samples = []
        for i in range(moves + 10):
            for e in pg.event.get():
                if e.type == pg.QUIT:
                    raise InterruptedError("window closed")
            sync(r.device)
            t = time.perf_counter()
            a = torch.cat([act[:, 1:], act.new_full((1, 1), i % 4)], 1)
            nxt = generate(net, ctx, a, rng, steps=3)
            ctx = append_frame(ctx, nxt)
            act = a
            im = pixels(nxt)[0]
            win.blit(
                pg.transform.scale(
                    pg.surfarray.make_surface(im.swapaxes(0, 1)), (432, 264)
                ),
                (0, 0),
            )
            win.fill((20, 23, 29), (0, 264, 432, 26))
            win.blit(
                font.render("Breakout  |  uncapped benchmark", True, "white"), (8, 269)
            )
            pg.display.flip()
            sync(r.device)
            if i >= 10:
                samples.append(time.perf_counter() - t)
        report = dict(
            model="untrained speed check",
            widths=cfg["widths"],
            parameters=sum(p.numel() for p in net.parameters()),
            shape=FRAME_SHAPE,
            moves=moves,
            device=str(r.device),
            display=pg.display.get_driver(),
            fps=1 / np.mean(samples),
            median_ms=1000 * np.median(samples),
            p95_ms=1000 * np.percentile(samples, 95),
            steps=3,
            retries=0,
        )
        out.mkdir(exist_ok=True, parents=True)
        write_json(out / "benchmark.json", report)
        print(json.dumps(report))
    finally:
        pg.quit()


def main(a):
    smoke = a.cmd == "smoke"
    small = smoke or a.cmd == "bench"
    cfg = config(str(HERE / ("smoke.toml" if smoke else "h100.toml")))
    if a.out:
        cfg["out"] = str(a.out)
    cfg["data"] = str(a.data)
    cfg["game"] = "breakout"
    cfg["frame_shape"] = list(FRAME_SHAPE)
    cfg["small_replay"] = smoke
    if small:
        device = device_for(a.device)
        if device.type == "cuda":
            raise ValueError("local tests use CPU or MPS")
    else:
        h100()
        device = torch.device("cuda")
    r = BreakoutReplay(a.data, device, small=small)
    if a.cmd == "bench":
        return benchmark(r, cfg, a.moves, a.out or Path("runs/breakout-bench"))
    if a.cmd == "preflight":
        print("Confirmed CUDA replay bytes and sampled transitions:", ram_check(r))
        return
    if a.resume and load(a.resume)["config"].get("small_replay") != smoke:
        raise ValueError("cannot resume a different replay scope")
    if smoke:
        cfg["steps"] = a.steps
        if a.steps < 2:
            raise ValueError("smoke requires at least two steps")
        train(cfg, r, a.steps // 2, 2)
        tr = train(cfg, r, a.steps, 2, Path(cfg["out"]) / "latest.pt")
        assert tr == a.steps
        print("Local save/reload passed at step", tr)
    else:
        train(cfg, r, cfg["steps"], a.max_minutes, a.resume)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cmd", choices=("smoke", "bench", "preflight", "train"))
    p.add_argument("--data", type=Path, default=Path("data/breakout"))
    p.add_argument("--out", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "auto"), default="auto")
    p.add_argument("--moves", type=int, default=200)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--resume")
    p.add_argument("--max-minutes", type=float, default=15)
    p.add_argument("--respawn-retries", required=True, type=int, choices=[0])
    p.add_argument("--denoising-steps", required=True, type=int, choices=[3])
    main(p.parse_args())
