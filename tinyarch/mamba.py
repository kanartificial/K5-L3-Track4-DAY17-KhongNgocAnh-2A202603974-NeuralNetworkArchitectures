"""A tiny Mamba (selective state-space) block in plain PyTorch.

Follows Gu & Dao 2023 (arXiv:2312.00752), Algorithm 2 and Fig. 3, without the fused CUDA kernel:
the scan is a Python loop over time, which is fine for 28 steps (MNIST rows) and slow for 784 (pixels).

Per channel the state h has N numbers. At each step t:
    Δ_t, B_t, C_t = functions of the input x_t          <- "selective": they depend on x_t
    Ā_t = exp(Δ_t · A)                                  (A is learned but NOT input-dependent)
    h_t = Ā_t * h_{t-1} + Δ_t * B_t * x_t               (B̄ ≈ Δ·B, the simplification Mamba uses)
    y_t = C_t · h_t + D * x_t
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def selective_scan(x, delta, A, B, C, D):
    """x, delta: (batch, T, d). A: (d, N). B, C: (batch, T, N). D: (d,). Returns y: (batch, T, d)."""
    b, T, d = x.shape
    N = A.shape[1]
    h = torch.zeros(b, d, N, device=x.device, dtype=x.dtype)
    ys = []
    for t in range(T):
        dt_t = delta[:, t, :, None]
        h = torch.exp(dt_t * A[None, :, :]) * h + dt_t * B[:, t, None, :] * x[:, t, :, None]
        y_t = (h * C[:, t, None, :]).sum(dim=-1) + D[None, :] * x[:, t, :]
        ys.append(y_t)
    return torch.stack(ys, dim=1)


class MambaBlock(nn.Module):
    def __init__(self, dim, d_state=8, expand=2, d_conv=4):
        super().__init__()
        di = expand * dim
        self.di, self.N = di, d_state
        self.dt_rank = max(1, dim // 16)
        self.in_proj = nn.Linear(dim, 2 * di)                       # branch x and gate z
        self.conv = nn.Conv1d(di, di, d_conv, groups=di, padding=d_conv - 1)  # causal depthwise conv
        self.x_proj = nn.Linear(di, self.dt_rank + 2 * d_state, bias=False)  # -> Δ (low rank), B, C
        self.dt_proj = nn.Linear(self.dt_rank, di)
        A = torch.arange(1, d_state + 1).float().repeat(di, 1)      # S4D-real init: A = -(1..N)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(di))
        self.out_proj = nn.Linear(di, dim)

    def forward(self, u):                       # u: (B, T, dim)
        T = u.shape[1]
        x, z = self.in_proj(u).chunk(2, dim=-1)
        x = F.silu(self.conv(x.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, B, C = self.x_proj(x).split([self.dt_rank, self.N, self.N], dim=-1)
        delta = F.softplus(self.dt_proj(dt))    # Δ > 0, one per channel per step
        y = selective_scan(x, delta, -torch.exp(self.A_log), B, C, self.D)
        return self.out_proj(y * F.silu(z))     # gate, like the LSTM output gate
