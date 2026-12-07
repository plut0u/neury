"""Greedy inference using the pinned CleanRL Breakout DQN state dictionary."""

from pathlib import Path
import hashlib
import urllib.request
import cv2
import torch
from torch import nn

REPO = "cleanrl/BreakoutNoFrameskip-v4-dqn_atari-seed1"
REV = "e3a4164c72cd7c944eae9d78bf7d3e4cd5351932"
HASH = "718999621f9c42b5af6b96f890a13c5d3300c4502c5d14e4afc9d7b31206abac"
DEFAULT = Path("runs/breakout-prep/policy.pt")


def load(path=DEFAULT):
    path = Path(path)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(
            f"https://huggingface.co/{REPO}/resolve/{REV}/dqn_atari.cleanrl_model", tmp
        )
        if hashlib.sha256(tmp.read_bytes()).hexdigest() != HASH:
            raise ValueError("unexpected checkpoint")
        tmp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != HASH:
        raise ValueError("unexpected checkpoint")
    m = nn.Module()
    m.network = nn.Sequential(
        nn.Conv2d(4, 32, 8, 4),
        nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2),
        nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1),
        nn.ReLU(),
        nn.Flatten(),
        nn.Linear(3136, 512),
        nn.ReLU(),
        nn.Linear(512, 4),
    )
    m.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return m.network.eval().requires_grad_(False)


def gray(rgb):
    return cv2.cvtColor(
        cv2.resize(rgb, (84, 84), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY
    )
