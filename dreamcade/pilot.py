"""Explicitly invoked single-H100 preflight and budget-limited throughput sweep."""

import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import numpy as np
import torch
from .data import Replay, write_json
from .train import Trainer, config, sync


def h100():
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("expected exactly one CUDA H100 SXM 80 GB")
    props = torch.cuda.get_device_properties(0)
    if (
        "H100" not in props.name
        or "PCIE" in props.name.upper()
        or not (75 * 2**30 <= props.total_memory <= 82 * 2**30)
        or not torch.cuda.is_bf16_supported()
    ):
        raise RuntimeError(f"wrong GPU or BF16 unsupported: {props}")
    return props


def ram_check(r):
    # Independent disk oracle, including windows near opposite ends of the replay.
    from bisect import bisect_right

    boundaries = np.cumsum([0] + [s["frames"] for s in r.m["shards"]]).tolist()
    for split in r.splits:
        pool = r.splits[split]
        starts = pool[torch.linspace(0, len(pool) - 1, 8, device=r.device).long()]
        images, actions, target = r.window(starts)
        for i, start in enumerate(starts.tolist()):
            shard = bisect_right(boundaries, start) - 1
            j = start - boundaries[shard]
            with np.load(r.path / r.m["shards"][shard]["name"]) as raw:
                episode = np.searchsorted(raw["offsets"], j, side="right") - 1
                f = raw["frames"][j : j + 5]
                expected = raw["actions"][j - episode : j - episode + 4]
            fr = torch.cat([images[i], target[i : i + 1]]).permute(0, 2, 3, 1)
            assert np.array_equal(((fr + 1) * 127.5).round().byte().cpu().numpy(), f)
            assert np.array_equal(actions[i].cpu().numpy(), expected)
    arrays = [r.frames, r.actions, r.dones, r.offsets, *r.splits.values()]
    return sum(x.numel() * x.element_size() for x in arrays)


def scaled_lr(batch):
    return 1e-4 * math.sqrt(batch / 64)


def choose(rows, seconds=3 * 3600):
    ok = [r for r in rows if r["status"] == "ok"]
    if not ok:
        raise RuntimeError("no stable trial completed; do not start the main run")
    for r in ok:
        r["projected_targets"] = r["targets_per_sec"] * max(
            0, seconds - r["startup_sec"]
        )
    best = max(r["projected_targets"] for r in ok)
    return min(
        (r for r in ok if r["projected_targets"] >= 0.95 * best),
        key=lambda r: (r["peak_reserved_gib"], -r["projected_targets"]),
    )


def write_toml(path, c):
    def encode(v):
        return json.dumps(
            v
        )  # representable here: strings, numbers, booleans and flat lists

    path.write_text("".join(f"{k} = {encode(v)}\n" for k, v in c.items()))


def trial(a, c):
    row = dict(batch=a.batch, compiled=a.compiled, lr=scaled_lr(a.batch))
    try:
        r = Replay(c["data"], "cuda")
        c.update(batch=a.batch, compile=a.compiled, lr=row["lr"])
        tr = Trainer(c, r)
        torch.cuda.reset_peak_memory_stats()
        sync(r.device)
        t0 = time.perf_counter()
        losses = []
        for i in range(4 + 20):
            loss, grad = tr.update().tolist()
            if not math.isfinite(loss) or not math.isfinite(grad):
                raise FloatingPointError("nonfinite loss or gradient")
            losses.append(loss)
            if i == 3:
                sync(r.device)
                t1 = time.perf_counter()
        sync(r.device)
        dt = time.perf_counter() - t1
        row.update(
            status="ok",
            startup_sec=t1 - t0,
            targets_per_sec=20 * a.batch / dt,
            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
            peak_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
            first_loss=losses[0],
            last_loss=losses[-1],
            loss_range=[min(losses), max(losses)],
        )
        if np.median(losses[-5:]) > 2 * np.median(losses[:5]):
            row.update(
                status="unstable",
                error="last five median losses exceeded twice the first five",
            )
    except torch.OutOfMemoryError as exc:
        row.update(status="oom", error=str(exc))
    except Exception as exc:
        row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    write_json(a.result, row)


def sweep(a, c):
    if a.max_minutes <= 0:
        raise ValueError("pilot time must be positive")
    out = Path(a.out or "runs/pilot")
    out.mkdir(parents=True, exist_ok=True)
    selected = out / "selected.toml"
    if selected.exists():
        raise FileExistsError(f"{selected} exists; use a new pilot output directory")
    write_toml(out / "base.toml", c)
    rows = []
    deadline = time.monotonic() + a.max_minutes * 60
    # Measure all eager shapes before spending time compiling.
    variants = [(b, jit) for jit in (False, True) for b in (256, 512, 1024)]
    for i, (batch, jit) in enumerate(variants):
        path = out / f"{batch}-{'compiled' if jit else 'eager'}.json"
        path.unlink(missing_ok=True)
        args = [
            sys.executable,
            "-m",
            "dreamcade",
            "trial",
            "--config",
            str(out / "base.toml"),
            "--batch",
            str(batch),
            "--result",
            str(path),
        ]
        if jit:
            args.append("--compiled")
        allowance = max(0.01, (deadline - time.monotonic()) / (len(variants) - i))
        row = dict(batch=batch, compiled=jit, lr=scaled_lr(batch))
        with path.with_suffix(".log").open("w") as log:
            proc = subprocess.Popen(
                args, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
            )
            try:
                code = proc.wait(timeout=allowance)
                if code == 0 and path.exists():
                    row = json.loads(path.read_text())
                else:
                    row.update(status="failed", exit_code=code, log=log.name)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                row.update(status="timeout", limit_sec=allowance)
            except BaseException:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
                raise
        rows.append(row)
        write_json(out / "results.json", rows)
        print(json.dumps(row), flush=True)
    winner = choose(rows)
    write_json(out / "results.json", rows)
    c.update(batch=winner["batch"], compile=winner["compiled"], lr=winner["lr"])
    write_toml(selected, c)
    print(f"Main-run config: {selected}", flush=True)


def command(a):
    p = h100()
    c = config(a.config)
    if a.data:
        c["data"] = a.data
    if a.cmd == "trial":
        return trial(a, c)
    if a.cmd == "pilot":
        return sweep(a, c)
    r = Replay(c["data"], "cuda")
    nbytes = ram_check(r)
    tr = Trainer(dict(c, batch=8, compile=False), r)
    status = tr.update().tolist()
    if not all(map(math.isfinite, status)):
        raise FloatingPointError(status)
    print(
        json.dumps(
            dict(
                gpu=p.name,
                torch=torch.__version__,
                cuda=torch.version.cuda,
                replay_gib=nbytes / 2**30,
                windows={k: len(v) for k, v in r.splits.items()},
                bf16_loss=status[0],
            ),
            indent=2,
        )
    )
