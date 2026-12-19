"""Periodic 2D heat equation. Inputs are normalized (T - 300 K)/100 K."""
import torch


def laplacian(u):
    return sum(u.roll(s, d) - u for d in (-1, -2) for s in (-1, 1))


def step(u, r=0.15):
    """FTCS on a square grid, r = alpha * dt / dx**2."""
    if not 0 < r <= 0.25:
        raise ValueError("Require 0 < alpha*dt/dx² <= 0.25")
    return u + r * laplacian(u)


def simulate(initial, frames=52, r=0.15):
    if initial.ndim != 4 or initial.shape[1] != 1 or frames < 2:
        raise ValueError("Expected [B,1,H,W] and at least two frames")
    history = [initial]
    for _ in range(frames - 1):
        history.append(step(history[-1], r))
    return torch.stack(history, dim=1)


def initial_fields(n, seed, size=64, ood=False):
    """Random wrapped Gaussian peaks, amplitude scaled once at t=0."""
    g = torch.Generator().manual_seed(seed)
    axis = torch.arange(size, dtype=torch.float32) / size
    fields = torch.zeros(n, 1, size, size)
    count = torch.randint(1, 6, (n, 1, 1, 1), generator=g)
    lo, hi = (0.018, 0.032) if ood else (0.045, 0.11)
    for k in range(5):
        cx, cy, width, amp = torch.rand(4, n, 1, 1, 1, generator=g)
        x = (axis - cx + 0.5) % 1 - 0.5
        y = (axis[:, None] - cy + 0.5) % 1 - 0.5
        sigma = lo + width * (hi - lo)
        fields += (count > k) * (0.3 + 0.7 * amp) * torch.exp(
            -(x.square() + y.square()) / (2 * sigma.square()))
    peak = 0.4 + 0.6 * torch.rand(n, 1, 1, 1, generator=g)
    return fields / fields.amax((-2, -1), keepdim=True) * peak
