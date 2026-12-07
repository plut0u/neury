"""Collect complete Breakout games as frame-aligned RGB/RAM and transition-aligned actions/events."""

import argparse, json, time
from pathlib import Path
import numpy as np
import torch, cv2, gymnasium as gym, ale_py
from neury.data import sha, write_json
from .policy import load, gray, DEFAULT, REV, HASH, REPO
from .codec import crop, W, H, X0, Y0, ram_labels
from .protocol import ACTIONS

FRAME_KEYS = ("frames", "ram", "lives", "ale_frame")
STEP_KEYS = (
    "actions",
    "dones",
    "terminated",
    "truncated",
    "rewards",
    "random_branch",
    "serve_helper",
    "life_loss",
    "launch",
    "relaunch",
    "native_ticks",
)


class Game:
    def __init__(self):
        # CleanRL's policy sees max(t-1,t). Repeat in the wrapper so these last two
        # native frames are available. A second skip inside ALE would multiply the skip.
        self.env = gym.make(
            "ALE/Breakout-v5",
            frameskip=1,
            repeat_action_probability=0.0,
            full_action_space=False,
            max_num_frames_per_episode=108000,
        )
        self.ale = self.env.unwrapped.ale
        assert tuple(self.env.unwrapped.get_action_meanings()) == ACTIONS

    def reset(self, base, episode):
        self.id = episode
        self.seed = base + episode
        obs, _ = self.env.reset(seed=self.seed)
        self.rng = np.random.default_rng(np.random.SeedSequence([base, episode, 741]))
        self.stack = np.repeat(gray(obs)[None], 4, axis=0)
        self.ep = {k: [] for k in FRAME_KEYS + STEP_KEYS}
        self.ep["episode_id"] = self.id
        self.ep["episode_seed"] = self.seed
        self.seen_launch = False
        self.record(obs, self.ale.getRAM())
        self.active = True

    def record(self, obs, ram):
        e = self.ep
        e["frames"].append(crop(obs))
        e["ram"].append(ram.copy())
        e["lives"].append(self.ale.lives())
        e["ale_frame"].append(self.ale.getEpisodeFrameNumber())

    def advance(self, greedy, eps):
        e = self.ep
        rand = bool(self.rng.random() < eps)
        waiting = int(e["ram"][-1][101]) == 0
        helper = waiting and not rand
        a = int(self.rng.integers(4)) if rand else 1 if helper else int(greedy)
        prev_y = int(e["ram"][-1][101])
        lives = e["lives"][-1]
        reward = 0
        launch = relaunch = False
        penult = None
        last = None
        for t in range(1, 5):
            obs, r, te, tr, _ = self.env.step(a)
            reward += r
            penult, last = last, obs
            ram = self.ale.getRAM()
            y = int(ram[101])
            if prev_y == 0 and 0 < y <= 185:
                launch = True
                relaunch |= self.seen_launch
                self.seen_launch = True
            prev_y = y
            if te or tr:
                break
        self.record(last, ram)
        loss = self.ale.lives() < lives
        v = (a, te or tr, te, tr, reward, rand, helper, loss, launch, relaunch, t)
        for k, u in zip(STEP_KEYS, v):
            e[k].append(u)
        policy_frame = (
            gray(np.maximum(penult, last)) if penult is not None else gray(last)
        )
        self.stack = (
            np.concatenate([self.stack[1:], policy_frame[None]], axis=0)
            if not loss
            else np.repeat(policy_frame[None], 4, axis=0)
        )
        self.active = not (te or tr)
        return self.active


def write_shard(p, eps):
    arrays = {}
    for k in FRAME_KEYS + STEP_KEYS:
        dtype = (
            np.uint8
            if k in ("frames", "ram", "lives", "actions", "native_ticks")
            else np.int32
            if k == "ale_frame"
            else np.int16
            if k == "rewards"
            else bool
        )
        arrays[k] = np.concatenate([np.asarray(e[k], dtype=dtype) for e in eps])
    ball, paddle, bricks = ram_labels(arrays["ram"])
    arrays.update(
        ball_xy=ball,
        paddle_x=paddle,
        bricks_packed=np.packbits(bricks.reshape(-1, 108), axis=1, bitorder="little"),
    )
    arrays["offsets"] = np.r_[0, np.cumsum([len(e["frames"]) for e in eps])].astype(
        np.int64
    )
    arrays["episode_ids"] = np.array([e["episode_id"] for e in eps], dtype=np.int32)
    arrays["episode_seeds"] = np.array([e["episode_seed"] for e in eps], dtype=np.int64)
    arrays["modes"] = np.array(["dqn-epsilon"] * len(eps))
    tmp = p.with_suffix(".partial.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(p)
    return dict(name=p.name, frames=len(arrays["frames"]), sha256=sha(p))


@torch.inference_mode()
def run(out, frames=300000, n_envs=8, seed=7213, epsilon=0.25, weights=DEFAULT):
    if frames < 1 or n_envs < 1 or not 0 <= epsilon <= 1:
        raise ValueError("bad collection settings")
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"output is not empty: {out}")
    if frames >= 100000:
        gate = Path("runs/breakout-prep/crop-check.json")
        if not gate.is_file():
            raise ValueError(
                "run the local pilot and inspect the crop before large collection"
            )
        check = json.loads(gate.read_text())
        if (
            not check.get("reviewed")
            or check["shape"] != [H, W, 3]
            or check["policy_sha256"] != HASH
            or check["clear_ball_min_wh"] != [2, 2]
        ):
            raise ValueError("incompatible crop check")
    out.mkdir(exist_ok=True, parents=True)
    gym.register_envs(ale_py)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model = load(weights)
    games = [Game() for _ in range(n_envs)]
    nextid = 0
    for g in games:
        g.reset(seed, nextid)
        nextid += 1
    rom = Path(games[0].ale.getString("rom_file"))
    m = dict(
        version=1,
        game="breakout",
        env="ALE/Breakout-v5",
        actions=ACTIONS,
        frame_shape=[H, W, 3],
        seed=seed,
        frameskip=4,
        internal_frameskip=1,
        repeat_action_probability=0.0,
        rom_sha256=sha(rom),
        ale_version=ale_py.__version__,
        gym_version=gym.__version__,
        policy=REPO,
        policy_revision=REV,
        policy_sha256=HASH,
        epsilon=epsilon,
        n_envs=n_envs,
        crop=dict(x=X0, y=Y0, width=W, height=2 * H, y_stride=2),
        frames=0,
        transitions=0,
        episodes=0,
        shards=[],
    )
    buf = []
    written = 0
    seen = n_envs
    nextlog = 20000
    tic = time.monotonic()
    try:
        while any(g.active for g in games):
            active = [g for g in games if g.active]
            batch = (
                torch.from_numpy(np.stack([g.stack for g in active]))
                .float()
                .mul_(1 / 255)
            )
            qa = model(batch).argmax(1).tolist()
            for g, a in zip(active, qa):
                g.advance(a, epsilon)
                seen += 1
                if not g.active:
                    buf.append(g.ep)
                    written += len(g.ep["frames"])
                    m["frames"] += len(g.ep["frames"])
                    m["episodes"] += 1
                    m["transitions"] += len(g.ep["actions"])
                    if written >= 4096:
                        m["shards"].append(
                            write_shard(out / f"shard-{len(m['shards']):04d}.npz", buf)
                        )
                        buf = []
                        written = 0
                    if seen < frames:
                        g.reset(seed, nextid)
                        nextid += 1
                        seen += 1
            if seen >= nextlog:
                print(
                    f"collected {seen:,} frames; {m['episodes']} complete episodes; {seen / (time.monotonic() - tic):.0f} frames/s",
                    flush=True,
                )
                nextlog += 20000
        if buf:
            m["shards"].append(
                write_shard(out / f"shard-{len(m['shards']):04d}.npz", buf)
            )
        assert m["frames"] == seen and m["frames"] == m["transitions"] + m["episodes"]
        write_json(out / "manifest.json", m)
        print(
            f"{m['frames']:,} frames, {m['episodes']} full games, {len(m['shards'])} shards",
            flush=True,
        )
    finally:
        for g in games:
            g.env.close()
    return m


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=int, default=300000)
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=7213)
    a = p.parse_args()
    run(a.out, a.frames, a.envs, a.seed)
