"""Frame-stacked conditional EDM, with an explicit three-evaluation Euler sampler."""

import math
import torch
from torch import nn
from torch.nn import functional as F

DATA_SIGMA = 0.5


class Block(nn.Module):
    def __init__(self, a, b, emb):
        super().__init__()
        self.norm = nn.GroupNorm(math.gcd(a, 8), a)
        self.conv = nn.Conv2d(a, b, 3, padding=1)
        self.norm2 = nn.GroupNorm(math.gcd(b, 8), b)
        self.affine = nn.Linear(emb, 2 * b)
        self.out = nn.Conv2d(b, b, 3, padding=1)
        self.skip = nn.Identity() if a == b else nn.Conv2d(a, b, 1)

    def forward(self, x, e):
        h = self.conv(F.silu(self.norm(x)))
        scale, shift = self.affine(e)[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.out(F.silu(h))


class UNet(nn.Module):
    def __init__(self, widths, *, action_conditioning="history"):
        super().__init__()
        if action_conditioning not in ("history", "current"):
            raise ValueError(f"unknown action conditioning: {action_conditioning}")
        self.action_conditioning = action_conditioning
        a, b, c = widths
        e = 4 * a
        self.register_buffer("freq", torch.exp(torch.linspace(0, math.log(1000), 16)))
        self.actions = nn.Embedding(4, 16)
        self.cond = nn.Sequential(nn.Linear(128, e), nn.SiLU(), nn.Linear(e, e))
        self.enc = nn.Conv2d(15, a, 3, padding=1)
        self.b0 = Block(a, a, e)
        self.d1, self.b1 = nn.Conv2d(a, b, 4, 2, 1), Block(b, b, e)
        self.d2, self.mid = nn.Conv2d(b, c, 4, 2, 1), Block(c, c, e)
        self.u1 = Block(c + b, b, e)
        self.u0 = Block(b + a, a, e)
        self.out = nn.Sequential(
            nn.GroupNorm(math.gcd(8, a), a), nn.SiLU(), nn.Conv2d(a, 3, 3, padding=1)
        )

    @classmethod
    def from_config(cls, cfg):
        # Checkpoints written before the ablation always used the four-action stack.
        return cls(
            cfg["widths"], action_conditioning=cfg.get("action_conditioning", "history")
        )

    def action_features(self, actions):
        if self.action_conditioning == "current":
            # Preserve the original projection, parameter count and seed initialization.
            # Historical IDs never reach the embedding, even during the first training step.
            return F.pad(
                self.actions(actions[:, -1]), (3 * self.actions.embedding_dim, 0)
            )
        return self.actions(actions).flatten(1)

    def forward(self, x, actions, sigma, ctx_noise):
        def embed(v):
            v = v[:, None] * self.freq
            return torch.cat([v.sin(), v.cos()], dim=1)

        e = self.cond(
            torch.cat(
                [
                    embed(sigma.log() * 0.25),
                    embed(ctx_noise),
                    self.action_features(actions),
                ],
                dim=1,
            )
        )
        z0 = self.b0(self.enc(x), e)
        z1 = self.b1(self.d1(z0), e)
        h = self.mid(self.d2(z1), e)
        h = self.u1(torch.cat([F.interpolate(h, scale_factor=2), z1], 1), e)
        return self.out(
            self.u0(torch.cat([F.interpolate(h, scale_factor=2), z0], 1), e)
        )


def randn(shape, like, rng):
    return torch.randn(shape, device=like.device, dtype=torch.float32, generator=rng)


def predict_residual(net, noisy, ctx, actions, sigma, aug):
    scale = (sigma.square() + DATA_SIGMA**2).rsqrt()[:, None, None, None]
    return net(
        torch.cat([noisy * scale, ctx.flatten(1, 2)], 1), actions, sigma, aug
    ).float()


def edm_loss(net, ctx, actions, target, rng, context_noise):
    n = target.shape[0]
    sigma = (randn((n,), target, rng) * 1.2 - 0.4).exp().clamp(0.002, 20.0)
    # One quarter clean; the other levels tell the denoiser how noisy its evidence is.
    aug = torch.randint(4, (n,), device=target.device, generator=rng).float() * (
        context_noise / 3
    )
    ctx = ctx + randn(ctx.shape, target, rng) * aug[:, None, None, None, None]
    eps = randn(target.shape, target, rng)
    s = sigma[:, None, None, None]
    r = predict_residual(net, target + s * eps, ctx, actions, sigma, aug)
    # Algebraically equivalent to the EDM-weighted denoised-image MSE.
    expected = (s * target / DATA_SIGMA - DATA_SIGMA * eps) / (
        s.square() + DATA_SIGMA**2
    ).sqrt()
    return F.mse_loss(r, expected)


@torch.inference_mode()
def generate(net, ctx, actions, rng=None, initial=None, *, steps=3):
    if steps < 2:
        raise ValueError("Euler sampling needs at least two positive noise levels")
    n = len(ctx)
    levels = [
        (5 ** (1 / 7) + (i / (steps - 1)) * (0.002 ** (1 / 7) - 5 ** (1 / 7))) ** 7
        for i in range(steps)
    ]
    x = (randn(ctx[:, -1].shape, ctx, rng) if initial is None else initial) * levels[0]
    aug = ctx.new_zeros(n)
    for s, nxt in zip(levels, levels[1:] + [0.0]):
        residual = predict_residual(net, x, ctx, actions, ctx.new_full((n,), s), aug)
        denoised = (DATA_SIGMA**2 / (s * s + DATA_SIGMA**2)) * x + (
            s * DATA_SIGMA / math.sqrt(s * s + DATA_SIGMA**2)
        ) * residual
        x = denoised if nxt == 0 else x + (x - denoised) * ((nxt - s) / s)
    return x.clamp(-1, 1)


def append_frame(ctx, frame):
    return torch.cat((ctx[:, 1:], frame[:, None]), 1)


def pixels(x):
    return (
        x.detach()
        .clamp(-1, 1)
        .add(1)
        .mul(127.5)
        .round()
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .cpu()
        .numpy()
    )
