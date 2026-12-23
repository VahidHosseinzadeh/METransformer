"""A transport learned with the network, in place of MET's exact integer torus shift.

    T(d) f = Re F^-1( F f * exp(-i sum_k (A d)_k Omega_k(omega)) )

d is the displacement the lift measured (integer, wrapped into the torus), A (m x 2) a learned map
from it to a code, and Omega_1..Omega_m generators given by a small MLP of the frequency: smooth
in frequency, so local in space (the locality prior that scripts/free_transport.py found
necessary), and odd in omega, so that T(d) is unitary, a rotation of every frequency pair, as the
transforms of latent transform attention are orthogonal. Translation is Omega = (omega_x,
omega_y) with A = I; nothing here prefers it, and the transport starts near the identity. Every
T(d) is a Fourier multiplier, so they commute and compose, T(d1) T(d2) = T(d1 + d2) before
wrapping. The self-conjugate frequencies (DC, the Nyquist row and column) are never moved, as in
the probe; for an exact translation by an odd number of pixels they should flip sign.
"""
import math

import torch
import torch.nn as nn


def frequency_grid(H, W, dtype=torch.float32):
    """(H, W, 2) angular frequencies (omega_x, omega_y) in FFT order."""
    wy = 2 * math.pi * (torch.fft.fftfreq(H, dtype=dtype) * H)[:, None].expand(H, W) / H
    wx = 2 * math.pi * (torch.fft.fftfreq(W, dtype=dtype) * W)[None, :].expand(H, W) / W
    return torch.stack([wx, wy], dim=-1)


def odd_part(A):
    """A (m, H, W) -> its odd part under omega -> -omega (zero at self-conjugate frequencies)."""
    neg = torch.roll(torch.flip(A, (-2, -1)), (1, 1), (-2, -1))
    return 0.5 * (A - neg)


class LearnedTransport(nn.Module):
    def __init__(self, H, W, m=4, hidden=64):
        super().__init__()
        self.H, self.W, self.m = H, W, m
        self.register_buffer("grid", frequency_grid(H, W), persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2, hidden), nn.GELU(), nn.Linear(hidden, hidden),
                                 nn.GELU(), nn.Linear(hidden, m))
        with torch.no_grad():  # near the identity at the start
            self.mlp[-1].weight.mul_(0.01)
            self.mlp[-1].bias.zero_()
        self.A = nn.Parameter(torch.randn(m, 2) / math.sqrt(2))
        # False: calls without grad=True (the network's lift and read-out) use detached
        # generators, so only pair_loss (location) trains the transport, not the frame loss
        self.core_grad = True

    def omega(self):
        """The generators (m, H, W), odd in omega."""
        return odd_part(self.mlp(self.grid).permute(2, 0, 1))

    def wrap(self, d):
        """Displacements (..., 2) as (dx, dy) into [-W/2, W/2) x [-H/2, H/2): the same shifts
        on the torus."""
        size = torch.tensor([self.W, self.H], device=d.device, dtype=d.dtype)
        return torch.remainder(d + size // 2, size) - size // 2

    def forward(self, x, d, grad=None):
        """x (..., C, H, W), d (..., 2) with leading shapes that broadcast -> T(d) x (the
        broadcast leading shape). Computed in float32 (float64 for float64 inputs), also under
        autocast. grad: whether gradients reach the generators (default: core_grad)."""
        dtype = x.dtype
        work = torch.float64 if dtype == torch.float64 else torch.float32
        A, omega = self.A, self.omega()
        if not (self.core_grad if grad is None else grad):
            A, omega = A.detach(), omega.detach()
        with torch.autocast(device_type=x.device.type, enabled=False):
            z = self.wrap(d.long()).to(work) @ A.to(work).T  # (..., m)
            phase = torch.einsum("...m,mhw->...hw", z, omega.to(work))
            X = torch.fft.fft2(x.to(work))
            out = torch.fft.ifft2(X * torch.exp(-1j * phase)[..., None, :, :]).real
        return out.to(dtype)

    def pair_loss(self, frames, P, gaps=(1, 2, 3)):
        """The location loss: frame t+g predicted from frame t by the transport alone, moved
        by each slot's measured displacement P_{t+g} - P_t (small, so the gradient on the
        generators is coherent; the absolute paths the network uses reach half the torus).
        frames (B, T, C, H, W), P (B, K, T, 2) -> mean squared error over gaps, slots, frames.
        With several digits, the digits a slot does not follow add a constant to the loss."""
        losses = []
        for g in gaps:
            if g >= frames.shape[1]:
                break
            d = P[:, :, g:] - P[:, :, :-g]  # (B, K, T-g, 2)
            moved = self(frames[:, None, :-g], d, grad=True)  # (B, K, T-g, C, H, W)
            losses.append((moved - frames[:, None, g:].to(moved.dtype)).pow(2).mean())
        return torch.stack(losses).mean()

    @torch.no_grad()
    def translation_fit(self, kmax=6):
        """How close the transport is to translation, on the low frequencies |k|, |l| <= kmax
        (as scripts/free_transport.py's generator_fit): the least-squares map M with
        sum_k (A d)_k Omega_k(omega) ~ (M d) . omega; M = I and r2 = 1 for translation.
        -> dict(M (2 x 2), r2)."""
        g = frequency_grid(self.H, self.W, torch.float64).reshape(-1, 2).to(self.A.device)
        k = (torch.fft.fftfreq(self.H) * self.H).abs()[:, None].expand(self.H, self.W)
        l = (torch.fft.fftfreq(self.W) * self.W).abs()[None, :].expand(self.H, self.W)
        nyquist = (k == self.H / 2) | (l == self.W / 2)  # never moved by an odd phase
        sel = ((k <= kmax) & (l <= kmax) & ~((k == 0) & (l == 0)) & ~nyquist).reshape(-1)
        sel = sel.to(g.device)
        X = g[sel]  # (n, 2)
        G = self.omega().reshape(self.m, -1).T.double()[sel] @ self.A.double()  # (n, 2): phase per unit d
        M = torch.linalg.lstsq(X, G).solution  # G ~ X M: the phase of d is ~ (M d) . omega
        r2 = 1 - (G - X @ M).pow(2).sum() / G.pow(2).sum().clamp_min(1e-12)
        return {"M": M.tolist(), "r2": float(r2)}
