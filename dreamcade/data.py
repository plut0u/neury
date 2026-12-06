"""Portable episode shards and the contiguous replay used by both backends."""

import hashlib
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .game import ACTIONS, Snake, bot


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2) + "\n")
    tmp.replace(path)


def collect(out, frames=200000, size=8, seed=7, shard_frames=4096):
    out = Path(out)
    if frames < 1 or shard_frames < 1:
        raise ValueError("frame and shard targets must be positive")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise FileExistsError(f"choose an empty output directory: {out}")
    g = Snake(size, seed)
    rng = np.random.default_rng(seed + 1)
    manifest = dict(
        version=1,
        game="snake",
        board_size=size,
        seed=seed,
        actions=ACTIONS,
        frames=0,
        transitions=0,
        episodes=0,
        shards=[],
        coverage={},
    )
    counts = {k: 0 for k in ("growth", "turns", "ignored_reversals", "terminals")}
    hist = np.zeros(4, int)
    while manifest["frames"] < frames:
        obs, acts, ends, offsets, modes = [], [], [], [0], []
        while len(obs) < shard_frames and len(obs) + manifest["frames"] < frames:
            obs.append(g.reset())
            mode = str(rng.choice(("food", "wander", "random"), p=(0.65, 0.20, 0.15)))
            modes.append(mode)
            while not g.done:
                a = bot(g, rng, mode)
                old_dir, length = g.direction, len(g.body)
                img, done = g.step(a)
                obs.append(img)
                acts.append(a)
                ends.append(done)
                hist[a] += 1
                counts["growth"] += len(g.body) > length
                counts["turns"] += g.direction != old_dir
                counts["ignored_reversals"] += a == (old_dir + 2) % 4
                counts["terminals"] += done
            offsets.append(len(obs))
        p = out / f"shard-{len(manifest['shards']):04d}.npz"
        np.savez_compressed(
            p,
            frames=np.stack(obs),
            actions=np.array(acts, np.uint8),
            dones=np.array(ends, bool),
            offsets=np.array(offsets, np.int64),
            modes=np.array(modes),
        )
        manifest["shards"].append(dict(name=p.name, sha256=sha(p), frames=len(obs)))
        manifest["frames"] += len(obs)
        manifest["transitions"] += len(acts)
        manifest["episodes"] += len(modes)
    manifest["coverage"] = dict(**counts, action_counts=hist.tolist())
    write_json(out / "manifest.json", manifest)
    return manifest


def inspect(path):
    path = Path(path)
    m = json.loads((path / "manifest.json").read_text())
    lengths, modes = [], {}
    saved = False
    for s in m["shards"]:
        assert sha(path / s["name"]) == s["sha256"], "shard checksum mismatch"
        with np.load(path / s["name"]) as d:
            lens = np.diff(d["offsets"]) - 1
            lengths.extend(lens)
            for mode in d["modes"]:
                modes[str(mode)] = modes.get(str(mode), 0) + 1
            assert np.array_equal(np.flatnonzero(d["dones"]), np.cumsum(lens) - 1)
            if not saved:
                start, stop = d["offsets"][int(lens.argmax()) :][:2]
                imgs = [
                    Image.fromarray(f).resize((256, 256), Image.Resampling.NEAREST)
                    for f in d["frames"][start : min(stop, start + 96)]
                ]
                imgs[0].save(
                    path / "replay.gif",
                    save_all=True,
                    append_images=imgs[1:],
                    duration=125,
                    loop=0,
                )
                saved = True
    return dict(
        frames=m["frames"],
        episodes=m["episodes"],
        transitions=m["transitions"],
        length_percentiles=np.percentile(lengths, [0, 50, 95, 100]).tolist(),
        policies=modes,
        **m["coverage"],
    )


class Replay:
    """frames[i] + actions[i] -> frames[i+1]. Terminal frames have action sentinel -1."""

    def __init__(self, path, device="cpu"):
        import torch

        self.path = Path(path)
        p = self.path / "manifest.json"
        self.identity = sha(p)
        self.m = m = json.loads(p.read_text())
        if m["version"] != 1 or m["actions"] != list(ACTIONS):
            raise ValueError("incompatible dataset")
        n = m["frames"]
        self.frames = torch.empty((n, 3, 64, 64), dtype=torch.uint8, device=device)
        self.actions = torch.full((n,), -1, dtype=torch.int64, device=device)
        self.dones = torch.zeros(n, dtype=torch.bool, device=device)
        eps, at = [], 0
        for s in m["shards"]:
            sp = self.path / s["name"]
            if sha(sp) != s["sha256"]:
                raise ValueError(f"corrupt shard {sp}")
            with np.load(sp) as d:
                fr, acts, done, off = (
                    d["frames"],
                    d["actions"],
                    d["dones"],
                    d["offsets"],
                )
                end = at + len(fr)
                if off[0] != 0 or off[-1] != len(fr) or (np.diff(off) < 2).any():
                    raise ValueError("bad episode offsets")
                lens = np.diff(off) - 1
                if (
                    len(acts) != lens.sum()
                    or len(done) != len(acts)
                    or (acts >= 4).any()
                    or not np.array_equal(np.flatnonzero(done), np.cumsum(lens) - 1)
                ):
                    raise ValueError("bad transitions")
                ai = np.full(len(fr), -1, dtype=np.int64)
                di = np.zeros(len(fr), bool)
                mask = np.ones(len(fr), bool)
                mask[off[1:] - 1] = False
                ai[mask], di[mask] = acts, done
                self.frames[at:end].copy_(torch.from_numpy(fr).permute(0, 3, 1, 2))
                self.actions[at:end].copy_(torch.from_numpy(ai))
                self.dones[at:end].copy_(torch.from_numpy(di))
                eps.extend(zip((at + off[:-1]).tolist(), (at + off[1:]).tolist()))
                at = end
        if at != n:
            raise ValueError("bad manifest length")
        self.device = torch.device(device)
        self.offsets = torch.tensor(eps, device=device)
        # Remove episodes too short for four context frames and one target.
        eligible = [i for i, (a, b) in enumerate(eps) if b - a >= 5]
        if len(eligible) < 3:
            raise ValueError(
                "need at least three eligible episodes; collect more frames"
            )
        ids = np.random.default_rng(2026).permutation(eligible)
        k = max(1, round(len(ids) * 0.05))
        self.splits, self.episodes = {}, {}
        for name, subset in [
            ("val", ids[:k]),
            ("test", ids[k : 2 * k]),
            ("train", ids[2 * k :]),
        ]:
            self.episodes[name] = [eps[i] for i in subset]
            starts = np.concatenate(
                [np.arange(a, b - 4) for a, b in self.episodes[name]]
            )
            self.splits[name] = torch.tensor(starts, device=device)
        self.steps = torch.arange(4, device=device)

    def window(self, start):
        idx = start[:, None] + self.steps
        return (
            self.frames[idx].float().div_(127.5).sub_(1),
            self.actions[idx],
            self.frames[start + 4].float().div_(127.5).sub_(1),
        )

    def sample(self, split, batch, rng):
        import torch

        pool = self.splits[split]
        idx = torch.randint(len(pool), (batch,), device=self.device, generator=rng)
        return self.window(pool[idx])


class SeedBank:
    """Only fetch small held-out seeds for play, without keeping the replay in RAM."""

    def __init__(self, path, limit=64):
        p = Path(path)
        self.identity = sha(p / "manifest.json")
        self.m = json.loads((p / "manifest.json").read_text())
        eligible = []
        for s in self.m["shards"]:
            with np.load(p / s["name"]) as d:
                for a, b in zip(d["offsets"][:-1], d["offsets"][1:]):
                    if b - a >= 5:
                        eligible.append((s["name"], int(a)))
        ids = np.random.default_rng(2026).permutation(len(eligible))
        k = max(1, round(len(ids) * 0.05))
        grouped = {}
        for idx in ids[k : 2 * k][:limit]:
            name, start = eligible[idx]
            grouped.setdefault(name, []).append(start)
        self.seeds = []
        for name, starts in grouped.items():
            s = next(x for x in self.m["shards"] if x["name"] == name)
            if sha(p / name) != s["sha256"]:
                raise ValueError(f"corrupt seed shard {name}")
            with np.load(p / name) as d:
                f, actions, offsets = d["frames"], d["actions"], d["offsets"]
                for start in starts:
                    ai = start - int(np.searchsorted(offsets, start))
                    self.seeds.append(
                        (f[start : start + 4].copy(), actions[ai : ai + 3].copy())
                    )
        if not self.seeds:
            raise ValueError("no held-out seed episodes")


def smoke_subset(source, dest):
    """Reuse the first complete production shard without splitting an episode."""
    import shutil

    source, dest = Path(source), Path(dest)
    m = json.loads((source / "manifest.json").read_text())
    s = m["shards"][0]
    src = source / s["name"]
    if sha(src) != s["sha256"]:
        raise ValueError("source shard checksum mismatch")
    dest.mkdir(parents=True, exist_ok=True)
    if any(dest.iterdir()):
        raise FileExistsError(f"choose an empty directory: {dest}")
    shutil.copyfile(src, dest / s["name"])
    with np.load(src) as d:
        hist = np.bincount(d["actions"], minlength=4)
        m.update(
            shards=[s],
            frames=s["frames"],
            transitions=len(d["actions"]),
            episodes=len(d["offsets"]) - 1,
            coverage=dict(action_counts=hist.tolist(), terminals=int(d["dones"].sum())),
            parent_manifest=sha(source / "manifest.json"),
        )
    write_json(dest / "manifest.json", m)
