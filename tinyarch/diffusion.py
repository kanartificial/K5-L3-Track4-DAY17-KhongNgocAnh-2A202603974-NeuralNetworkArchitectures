"""Tiny DDPM on MNIST (Ho et al. 2020, arXiv:2006.11239), with a small U-Net as the denoiser.

The architecture lesson: a diffusion model is not a new layer type. Its denoiser is a CNN U-Net
with self-attention at the lowest resolution (DDPM puts attention at 16x16; here 7x7), or a
Transformer (DiT). Sampling runs that network once per step, so latency = steps x one forward pass.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import SelfAttention


class Schedule:
    """Linear beta schedule. DDPM uses T=1000, beta 1e-4 -> 0.02. We use T=200 and scale beta_max
    by 1000/T (0.1) so that alpha_bar_T is still ~0 (pure noise) at the last step."""
    def __init__(self, T=200, beta1=1e-4, betaT=None):
        betaT = betaT if betaT is not None else 0.02 * 1000 / T
        self.T = T
        self.beta = torch.linspace(beta1, betaT, T)
        self.alpha = 1 - self.beta
        self.abar = torch.cumprod(self.alpha, 0)


def q_sample(x0, t, noise, sched):
    """Forward process: jump straight to step t.  x_t = sqrt(abar_t) x0 + sqrt(1 - abar_t) eps."""
    abar = sched.abar.to(x0.device)[t].reshape(-1, *([1] * (x0.ndim - 1)))
    return abar.sqrt() * x0 + (1 - abar).sqrt() * noise


def diffusion_loss(model, x0, sched):
    """DDPM 'simple' loss: pick a random t, add noise, ask the network which noise was added."""
    t = torch.randint(0, sched.T, (x0.shape[0],), device=x0.device)
    noise = torch.randn_like(x0)
    xt = q_sample(x0, t, noise, sched)
    return F.mse_loss(model(xt, t), noise)


def time_embedding(t, dim):
    """Sinusoidal embedding of the step t (same idea as positional encoding in part 04)."""
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    a = t.float()[:, None] * f[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, tdim):
        super().__init__()
        self.n1, self.n2 = nn.GroupNorm(8, cin), nn.GroupNorm(8, cout)
        self.c1, self.c2 = nn.Conv2d(cin, cout, 3, padding=1), nn.Conv2d(cout, cout, 3, padding=1)
        self.t = nn.Linear(tdim, cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, temb):
        h = self.c1(F.silu(self.n1(x))) + self.t(temb)[:, :, None, None]   # tell every block "which step"
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)                                              # residual (part 02)


class AttnBlock(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.n, self.attn = nn.GroupNorm(8, c), SelfAttention(c, heads=4)

    def forward(self, x):
        B, C, H, W = x.shape
        t = self.n(x).flatten(2).transpose(1, 2)
        return x + self.attn(t).transpose(1, 2).view(B, C, H, W)


class TinyUNet(nn.Module):
    """28 -> 14 -> 7 (attention) -> 14 -> 28, with skip connections across (the 'U')."""
    def __init__(self, c=32, tdim=64):
        super().__init__()
        self.tdim = tdim
        self.tmlp = nn.Sequential(nn.Linear(tdim, tdim), nn.SiLU(), nn.Linear(tdim, tdim))
        self.inc = nn.Conv2d(1, c, 3, padding=1)
        self.d1, self.d2 = ResBlock(c, c, tdim), ResBlock(c, 2 * c, tdim)
        self.mid1, self.mid_attn, self.mid2 = ResBlock(2 * c, 2 * c, tdim), AttnBlock(2 * c), ResBlock(2 * c, 2 * c, tdim)
        self.u2, self.u1 = ResBlock(4 * c, c, tdim), ResBlock(2 * c, c, tdim)
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t):
        te = self.tmlp(time_embedding(t, self.tdim))
        h0 = self.d1(self.inc(x), te)                   # 28x28, c
        h1 = self.d2(F.avg_pool2d(h0, 2), te)           # 14x14, 2c
        m = F.avg_pool2d(h1, 2)                         # 7x7
        m = self.mid2(self.mid_attn(self.mid1(m, te)), te)
        u = self.u2(torch.cat([F.interpolate(m, scale_factor=2), h1], 1), te)   # skip from the way down
        u = self.u1(torch.cat([F.interpolate(u, scale_factor=2), h0], 1), te)
        return self.out(u)


@torch.no_grad()
def sample_ddpm(model, sched, n, device="cpu"):
    """Ancestral sampling: T network calls."""
    x = torch.randn(n, 1, 28, 28, device=device)
    beta, alpha, abar = (v.to(device) for v in (sched.beta, sched.alpha, sched.abar))
    for t in reversed(range(sched.T)):
        eps = model(x, torch.full((n,), t, device=device))
        x = (x - beta[t] / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()
        if t > 0:
            x = x + beta[t].sqrt() * torch.randn_like(x)
    return x


@torch.no_grad()
def sample_ddim(model, sched, n, steps=20, device="cpu", eta=1.0):
    """DDIM (Song et al. 2020, arXiv:2010.02502, Eq. 12): jump over `steps` of the T training steps,
    so the network is called `steps` times. eta = 0 is deterministic; eta = 1 adds DDPM-like noise at
    each jump. On this tiny model eta = 1 gives clearly better digits than eta = 0 (try both)."""
    x = torch.randn(n, 1, 28, 28, device=device)
    abar = sched.abar.to(device)
    ts = torch.linspace(sched.T - 1, 0, steps).long().tolist()
    for i, t in enumerate(ts):
        eps = model(x, torch.full((n,), t, device=device))
        x0 = ((x - (1 - abar[t]).sqrt() * eps) / abar[t].sqrt()).clamp(-0.4243, 2.8216)  # MNIST range
        if i + 1 == len(ts):
            return x0
        ab_prev = abar[ts[i + 1]]
        sigma = eta * ((1 - ab_prev) / (1 - abar[t]) * (1 - abar[t] / ab_prev)).sqrt()
        eps = (x - abar[t].sqrt() * x0) / (1 - abar[t]).sqrt()          # noise consistent with clamped x0
        x = ab_prev.sqrt() * x0 + (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps + sigma * torch.randn_like(x)
    return x
