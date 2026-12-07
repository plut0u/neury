import contextlib
import copy
import json
import math
import os
from pathlib import Path
import time
import tomllib
import torch
from PIL import Image, ImageDraw
from .data import Replay, collect, smoke_subset, write_json
from .model import UNet, append_frame, edm_loss, generate, pixels


def config(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


def device_for(choice):
    if choice == "auto":
        choice = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if choice == "cpu":
        torch.set_num_threads(min(4, os.cpu_count() or 1))
    return torch.device(choice)


def amp(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda"
        else contextlib.nullcontext()
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()


def generator(device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def load(path):
    return torch.load(path, map_location="cpu", weights_only=True)


def log(path, obj):
    with open(path, "a") as f:
        f.write(json.dumps(obj, allow_nan=False) + "\n")


class Trainer:
    def __init__(self, cfg, replay, resume=None):
        self.cfg = dict(cfg)
        self.r = replay
        d = self.device = replay.device
        torch.manual_seed(cfg["seed"])
        self.model = UNet.from_config(cfg).to(d)
        self.ema = copy.deepcopy(self.model).requires_grad_(False).eval()
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=cfg["lr"])
        self.rng = generator(d, cfg["seed"] + 1)
        self.step = self.seen = 0
        if resume:
            pk = load(resume)
            if pk["format"] != 1 or pk["dataset"] != replay.identity:
                raise ValueError("dataset or format mismatch on resume")
            if (
                pk["config"].get("action_conditioning", "history")
                != self.model.action_conditioning
            ):
                raise ValueError("incompatible resume setting action_conditioning")
            for key in ["widths", "batch", "lr", "ema", "context_noise", "seed"]:
                if pk["config"][key] != cfg[key]:
                    raise ValueError(f"incompatible resume setting {key}")
            self.model.load_state_dict(pk["weights"])
            self.ema.load_state_dict(pk["ema"])
            self.opt.load_state_dict(pk["optimizer"])
            self.step, self.seen = pk["step"], pk["seen"]
            if d.type == pk["device"]:
                self.rng.set_state(pk["rng"])
            else:
                self.rng.manual_seed(cfg["seed"] + self.step)
                print(
                    "Device changed on resume. Re-seeding the sampling stream.",
                    flush=True,
                )
        self.net = torch.compile(self.model) if cfg["compile"] else self.model

    def update(self):
        c = self.cfg
        ctx, acts, target = self.r.sample("train", c["batch"], self.rng)
        self.opt.zero_grad(set_to_none=True)
        with amp(self.device):
            loss = edm_loss(self.net, ctx, acts, target, self.rng, c["context_noise"])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
        self.opt.step()
        with torch.no_grad():
            # Warm up EMA so a very short checkpoint is useful for smoke tests.
            decay = min(c["ema"], (1 + self.step) / (10 + self.step))
            torch._foreach_lerp_(
                list(self.ema.parameters()), list(self.model.parameters()), 1 - decay
            )
        self.step += 1
        self.seen += c["batch"]
        return torch.stack([loss.detach(), grad.detach()])

    def save(self, path):
        path = Path(path)
        tmp = path.with_suffix(".partial")
        torch.save(
            dict(
                format=1,
                weights=self.model.state_dict(),
                ema=self.ema.state_dict(),
                optimizer=self.opt.state_dict(),
                step=self.step,
                seen=self.seen,
                config=self.cfg,
                dataset=self.r.identity,
                board_size=self.r.m["board_size"],
                actions=self.r.m["actions"],
                device=self.device.type,
                rng=self.rng.get_state(),
            ),
            tmp,
        )
        tmp.replace(path)


@torch.inference_mode()
def validation(tr):
    rng = generator(tr.device, 812)
    ctx, act, target = tr.r.sample("val", min(tr.cfg["batch"], 32), rng)
    with amp(tr.device):
        loss = edm_loss(tr.ema, ctx, act, target, rng, tr.cfg["context_noise"])
    return loss.item()


@torch.inference_mode()
def rollout_gif(net, r, out, step, horizon=32):
    first, last = max(r.episodes["val"], key=lambda pair: pair[1] - pair[0])
    first = min(first + 2, last - 5)
    ctx, _, _ = r.window(torch.tensor([first], device=r.device))
    rng = generator(r.device, 456)
    frames = []
    for k in range(min(horizon, last - first - 4)):
        acts = r.actions[first + k : first + k + 4][None]
        with amp(r.device):
            pred = generate(net, ctx, acts, rng)
        real = r.frames[first + k + 4].permute(1, 2, 0).cpu().numpy()
        canvas = Image.new("RGB", (264, 152), (24, 24, 32))
        canvas.paste(
            Image.fromarray(real).resize((128, 128), Image.Resampling.NEAREST), (0, 24)
        )
        canvas.paste(
            Image.fromarray(pixels(pred)[0]).resize(
                (128, 128), Image.Resampling.NEAREST
            ),
            (136, 24),
        )
        draw = ImageDraw.Draw(canvas)
        draw.text((4, 4), f"Real   t+{k + 1}", fill="white")
        draw.text((140, 4), "Model", fill="white")
        frames.append(canvas)
        ctx = append_frame(ctx, pred)
    path = Path(out) / f"rollout-{step:07d}.gif"
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=125, loop=0)
    return path


def train(cfg, replay, steps, minutes, resume=None):
    out = Path(cfg["out"])
    out.mkdir(parents=True, exist_ok=True)
    check = out / "latest.pt"
    if check.exists() and not resume:
        raise FileExistsError(f"{check} exists; resume it or choose --out")
    if minutes <= 0 or not math.isfinite(minutes):
        raise ValueError("time allowance must be positive and finite")
    tr = Trainer(cfg, replay, resume)
    if tr.step >= steps:
        raise ValueError(f"target step {steps} must exceed checkpoint step {tr.step}")
    start = lastsave = lastlog = time.monotonic()
    base = tr.step
    latest_eval = -1
    write_json(out / "config.json", cfg)

    def evaluate():
        v = validation(tr)
        gif = rollout_gif(tr.ema, replay, out, tr.step)
        log(out / "metrics.jsonl", dict(step=tr.step, val_loss=v, gif=gif.name))

    while tr.step < steps and time.monotonic() - start < minutes * 60:
        vals = tr.update().tolist()
        if not all(math.isfinite(x) for x in vals):
            raise FloatingPointError(f"nonfinite loss or gradient at update {tr.step}")
        now = time.monotonic()
        if tr.step % cfg["log_every"] == 0 or tr.step == 1:
            rec = dict(
                step=tr.step,
                frames_seen=tr.seen,
                loss=vals[0],
                grad_norm=vals[1],
                targets_per_sec=(tr.step - base)
                * cfg["batch"]
                / max(now - lastlog, 1e-9),
            )
            log(out / "metrics.jsonl", rec)
            print(json.dumps(rec), flush=True)
            base, lastlog = tr.step, now
        if tr.step % cfg["save_every"] == 0 or now - lastsave >= cfg["save_seconds"]:
            tr.save(check)
            lastsave = now
        if tr.step % cfg["eval_every"] == 0:
            evaluate()
            latest_eval = tr.step
    tr.save(check)
    if latest_eval != tr.step:
        evaluate()
    return tr.step


def command(a):
    d = device_for(a.device)
    if a.cmd == "evaluate":
        from .evaluation import evaluate_checkpoint

        evaluate_checkpoint(a, d)
        return
    cfg = config(a.config)
    for key in ("data", "out"):
        if getattr(a, key, None):
            cfg[key] = getattr(a, key)
    if a.cmd == "smoke" and not (Path(cfg["data"]) / "manifest.json").exists():
        if Path("data/snake/manifest.json").exists():
            smoke_subset("data/snake", cfg["data"])
        else:
            collect(cfg["data"], 3072, seed=810)
    r = Replay(cfg["data"], d)
    steps = a.steps if a.steps is not None else cfg["steps"]
    if steps < 1:
        raise ValueError("steps must be positive")
    if a.cmd == "smoke" and not a.resume and steps > 1:
        split = train(cfg, r, steps // 2, 5.0)
        path = Path(cfg["out"]) / "latest.pt"
        print(f"Resuming smoke from step {split}", flush=True)
        train(cfg, r, steps, 5.0, path)
    else:
        train(cfg, r, steps, getattr(a, "max_minutes", 5.0), a.resume)
