import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from .data import SeedBank, write_json
from .game import HEAD, PALETTE, terminal
from .model import UNet, append_frame, generate, pixels
from .train import amp, config, device_for, generator, load, sync


def current_direction(frames):
    def head(f):
        y, x = np.where(np.all(f == PALETTE[HEAD], axis=-1))
        return np.array([y.mean(), x.mean()])

    diff = head(frames[-1]) - head(frames[-2])
    return (
        (2 if diff[0] > 0 else 0)
        if abs(diff[0]) > abs(diff[1])
        else (1 if diff[1] > 0 else 3)
    )


class Player:
    def __init__(self, net, seeds, device, seed=90):
        self.net, self.seeds, self.device = net.eval(), seeds, device
        self.rng, self.choices = generator(device, seed), np.random.default_rng(seed)
        self.seed_id = -1
        self.reseed()

    def reseed(self):
        # Avoid immediately repeating a seed when multiple seeds are available.
        self.seed_id = (
            self.seed_id + 1 + int(self.choices.integers(max(1, len(self.seeds) - 1)))
        ) % len(self.seeds)
        frames, actions = self.seeds[self.seed_id]
        self.ctx = (
            torch.from_numpy(frames).to(self.device).permute(0, 3, 1, 2)[None].float()
            / 127.5
            - 1
        )
        self.hist = torch.tensor(actions, device=self.device, dtype=torch.long)[None]
        self.action = current_direction(frames)
        self.pending_reset = False
        self.image = frames[-1]
        return self.image

    @torch.inference_mode()
    def advance(self, action=None):
        if self.pending_reset:
            return self.reseed(), False
        if action is not None:
            self.action = action
        actions = torch.cat([self.hist, self.hist.new_full((1, 1), self.action)], dim=1)
        with amp(self.device):
            pred = generate(self.net, self.ctx, actions, self.rng)
        self.ctx = append_frame(self.ctx, pred)
        self.hist = actions[:, 1:]
        self.image = pixels(pred)[0]
        self.pending_reset = terminal(self.image)
        return self.image, True


def draw(pg, win, font, img, label):
    surf = pg.surfarray.make_surface(img.swapaxes(0, 1))
    win.blit(pg.transform.scale(surf, (512, 512)), (0, 0))
    win.fill((18, 23, 34), (0, 512, 512, 32))
    win.blit(font.render(label, True, (220, 232, 235)), (8, 519))
    pg.display.flip()


def keyboard(pg, event, player):
    if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
        return False
    if event.type == pg.KEYDOWN:
        mapping = {pg.K_UP: 0, pg.K_RIGHT: 1, pg.K_DOWN: 2, pg.K_LEFT: 3}
        if event.key in mapping:
            player.action = mapping[event.key]
        elif event.key == pg.K_r:
            player.reseed()
    return True


def interactive(pg, win, font, player):
    clock = pg.time.Clock()
    elapsed, generated, fps = time.perf_counter(), 0, 0.0
    draw(
        pg,
        win,
        font,
        player.image,
        "Seed   |   Arrows to steer   R to reseed   Esc to quit",
    )
    while True:
        for event in pg.event.get():
            if not keyboard(pg, event, player):
                return
        img, new = player.advance()
        generated += int(new)
        now = time.perf_counter()
        if now - elapsed >= 1:
            fps, elapsed, generated = generated / (now - elapsed), now, 0
        label = (
            "Terminal   |   Reseeding"
            if player.pending_reset
            else "Arrows   |   R reseed   Esc quit"
        )
        draw(pg, win, font, img, f"{fps:.1f} generated FPS    {label}")
        clock.tick(8)


def benchmark(pg, win, font, c, seeds, d, moves):
    if moves < 1:
        raise ValueError("moves must be positive")
    rows = []
    for widths in [c["widths"], [24, 48, 72]]:
        torch.manual_seed(c["seed"])
        p = Player(UNet(widths).to(d), seeds, d)
        timings = []
        # No tick/sleep. Include frame download, terminal check, SDL blit and flip.
        for i in range(moves + 10):
            pg.event.pump()
            sync(d)
            start = time.perf_counter()
            if p.pending_reset:
                p.reseed()
            img, _ = p.advance(i % 4)
            draw(pg, win, font, img, "Dreamcade   |   Measuring generated FPS")
            sync(d)
            if i >= 10:
                timings.append(time.perf_counter() - start)
        row = dict(
            widths=widths,
            device=str(d),
            display=pg.display.get_driver(),
            moves=moves,
            fps=1 / np.mean(timings),
            median_ms=np.median(timings) * 1000,
            p95_ms=np.percentile(timings, 95) * 1000,
        )
        print(json.dumps(row), flush=True)
        rows.append(row)
        if row["fps"] >= 8 or widths == [24, 48, 72]:
            break
    return {
        "runs": rows,
        "selected_widths": max(rows, key=lambda x: x["fps"])["widths"],
    }


def command(a):
    os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
    import pygame as pg

    d = device_for(a.device)
    c = config(a.config) if a.cmd == "bench" else {}
    pk = load(a.checkpoint) if a.cmd == "play" else None
    bank = SeedBank(a.data or (pk["config"]["data"] if pk else c["data"]))
    if pk and (
        bank.identity != pk["dataset"] or bank.m["board_size"] != pk["board_size"]
    ):
        raise ValueError("seed dataset does not match checkpoint")
    pg.display.init()
    pg.font.init()
    try:
        win = pg.display.set_mode((512, 544))
        pg.display.set_caption("Dreamcade · Snake")
        font = pg.font.Font(None, 22)
        if pk:
            net = UNet(pk["config"]["widths"]).to(d)
            net.load_state_dict(pk["ema"])
            interactive(pg, win, font, Player(net, bank.seeds, d))
        else:
            report = benchmark(pg, win, font, c, bank.seeds, d, a.moves)
            out = Path(a.out or "runs/bench")
            out.mkdir(exist_ok=True, parents=True)
            write_json(out / "benchmark.json", report)
    finally:
        pg.quit()
