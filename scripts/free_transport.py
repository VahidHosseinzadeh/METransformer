"""Step 3 probe: does an LTA-style transport with free generators learn translation (motion
equivariance) from reconstruction alone?

    python -m scripts.free_transport --gens tied free2 free4 --seeds 1 2 3 --out runs/free_transport.json

Videos of one rigid digit moving on the torus (frames only). An encoder E (a generic CNN on the
stacked frame pair, circular padding, global average pooling: nothing in it knows about
displacements) reads (f_a, f_b) and gives a code z. A transport, as in LTA, is the exponential of
a linear combination of generators: in the pixel domain a phase rotation per Fourier frequency,

    T(z) f = Re IFFT( FFT(f) * exp(-i sum_k z_k Omega_k(omega)) ),

with the phases odd in omega: a unitary rotation of each frequency pair, as LTA's transforms are
orthogonal. Translations are exact up to the Nyquist row and column (tiny for digits). tied:
Omega = (omega_x, omega_y), translations (MET's transport, z the displacement in px); freeM: M
generator tables learned with E, one free phase per frequency; smoothM: M generators given by a
small MLP of the frequency (smooth in frequency = local in space: a locality prior, not a
translation prior; it also expresses dispersive and other all-pass filters). A trailing n
(freenM, smoothnM) rescales every generator to the RMS phase of the translation tables: z . Omega
is unchanged by z -> cz, Omega -> Omega / c, and without the rescaling both factors start small,
a saddle at the identity that some seeds never leave (smooth2 seed 2: recon 1.0). The only loss
is the reconstruction of f_b from T(E(f_a, f_b)) f_a for frame gaps 1..3. With --blur s0 the
loss compares both frames blurred by a Gaussian of s0 px at the start, shrinking linearly to
none by the middle of training (coarse to fine, as in classical optical flow: at low
frequencies the phase z . Omega barely wraps, so the slope is found before the fine detail).
The transports are Fourier multipliers, so they commute with the blur; the encoder reads the
sharp frames, and every probe uses sharp frames. With --whiten the code is whitened over the batch
(CodeWhitening), against the dimensional collapse in which failed smooth runs end. With --d4
both frames of every training pair undergo the same random rotation by a multiple of 90 degrees
and optional transpose, which leaves the motion statistics unchanged and makes the digits'
spectrum isotropic on average (d4).

Probes on MNIST test digits:
  recon       reconstruction MSE of held-out pairs (relative to the unmoved frame's)
  holonomy    |z_ac - z_ab - z_bc| / |z_ac| for consecutive triples (LTA's compositionality)
  equivariance  the code of a digit f moved by v applied to other content g: |T(z(f, S_v f)) g -
              S_v g|^2 / |g|^2, g another test digit (eq_digit) or smoothed noise (eq_noise),
              v on a grid within the training range (|v| <= 8 px per axis) and beyond (9..14)
  norm_noise  |T(z) g|^2 / |g|^2 for noise g: 1 for a unitary transport
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from metransformer.ops import torus_shift
from moving_mnist.data import TEST_SEED, make_dataset

H = W = 36


def freq_grid():
    k = torch.fft.fftfreq(H) * H  # centered integer frequencies
    l = torch.fft.fftfreq(W) * W
    wy = 2 * np.pi * k[:, None].expand(H, W) / H
    wx = 2 * np.pi * l[None, :].expand(H, W) / W
    return wx, wy


def self_conjugate():
    """(H, W) mask of the frequencies equal to their own negative (DC and Nyquist rows/columns)."""
    k = torch.arange(H)[:, None]
    l = torch.arange(W)[None, :]
    return ((k == 0) | (k == H // 2)) & ((l == 0) | (l == W // 2))


def odd(A):
    """A (m, H, W) -> its odd part under omega -> -omega (zero at self-conjugate frequencies)."""
    neg = torch.roll(torch.flip(A, (1, 2)), (1, 1), (1, 2))
    return 0.5 * (A - neg)


class Transport(nn.Module):
    def __init__(self, kind, m, normalize=False):
        super().__init__()
        wx, wy = freq_grid()
        self.kind, self.normalize = kind, normalize
        self.rms = float(odd(torch.stack([wx, wy])).pow(2).mean().sqrt())  # of a 1-px shift
        if kind == "tied":  # exact integer shifts: omega_Nyquist = -pi, the real part gives (-1)^v
            self.register_buffer("tied", torch.stack([wx, wy]))
            self.m = 2
        elif kind == "smooth":  # Omega_k(omega) = MLP(omega_x, omega_y)_k, near zero at the start
            self.m = m
            self.register_buffer("grid", torch.stack([wx, wy], dim=-1))  # (H, W, 2)
            self.mlp = nn.Sequential(nn.Linear(2, 64), nn.GELU(), nn.Linear(64, 64), nn.GELU(),
                                     nn.Linear(64, m))
            with torch.no_grad():
                self.mlp[-1].weight.mul_(0.01)
                self.mlp[-1].bias.zero_()
        else:  # near the identity at the start, so the first gradients are coherent
            self.m = m
            self.A = nn.Parameter(0.01 * torch.randn(m, H, W))

    def omega(self):
        """Phase tables, odd under omega -> -omega (zero at self-conjugate frequencies): the
        transport is unitary, a rotation of every frequency pair, as LTA's transforms are
        orthogonal. (With raw tables the real part turns an even phase part into a cosine
        attenuation, and free generators learned to blur: norm 0.08, runs/free_transport_
        nonunitary.log.) Integer translations lose exactness only on the Nyquist row and column,
        where their phases are odd modulo 2 pi alone, for tied and free alike."""
        if self.kind == "tied":
            return odd(self.tied)
        om = odd(self.mlp(self.grid).permute(2, 0, 1) if self.kind == "smooth" else self.A)
        if self.normalize:
            om = om * (self.rms / om.pow(2).mean(dim=(1, 2), keepdim=True).sqrt().clamp_min(1e-8))
        return om

    def forward(self, f, z):
        """f (B, 1, H, W), z (B, m) -> T(z) f."""
        phase = torch.einsum("bm,mhw->bhw", z, self.omega())
        out = torch.fft.ifft2(torch.fft.fft2(f[:, 0]) * torch.exp(-1j * phase))
        return out.real[:, None]


class CodeWhitening(nn.Module):
    """Decorrelates the code over the batch, as W-MSE whitens embeddings: every direction of the
    code space carries unit second moment, so the code cannot collapse onto fewer directions than
    the motion has. (Dimensional collapse is how the smooth runs fail: at the ~0.6 plateau the code
    has one non-zero variance, e.g. eigenvalues 122, 0.016, 0.005, 0.002, and every generator
    translates along one shared direction.) Uncentered, so the zero code stays the identity
    transport; running statistics at test time, as in BatchNorm."""

    def __init__(self, m, momentum=0.05):
        super().__init__()
        self.momentum = momentum
        self.register_buffer("second", torch.eye(m))

    def forward(self, z):
        if self.training:
            S = z.T @ z / len(z)
            with torch.no_grad():
                self.second.lerp_(S, self.momentum)
        else:
            S = self.second
        m = S.shape[0]
        S = S + (1e-5 + 1e-4 * S.diagonal().mean()) * torch.eye(m, dtype=S.dtype, device=S.device)
        L = torch.linalg.cholesky(S)
        return torch.linalg.solve_triangular(L, z.T, upper=False).T


class Encoder(nn.Module):
    def __init__(self, m, width=48, whiten=False):
        super().__init__()
        conv = lambda i, o, d: nn.Conv2d(i, o, 3, padding=d, dilation=d, padding_mode="circular")
        self.net = nn.Sequential(conv(2, width, 1), nn.GELU(), conv(width, width, 2), nn.GELU(),
                                 conv(width, width, 4), nn.GELU(), conv(width, width, 8), nn.GELU(),
                                 conv(width, width, 1), nn.GELU())
        self.head = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, m))
        self.whiten = CodeWhitening(m) if whiten else None

    def forward(self, a, b):
        z = self.head(self.net(torch.cat([a, b], dim=1)).mean(dim=(2, 3)))
        return self.whiten(z) if self.whiten is not None else z


def videos(train, n, T, seed):
    ds = make_dataset("data", train, T, T - 1, random=False, seed=seed, v_range=4,
                      motion_mode="harmonic", freeze=False, num_digits=1,
                      harmonic=dict(period=(6, 12)))
    ds.reset_rng()
    return torch.stack([ds[i][0] for i in range(n)])  # (n, T, 1, H, W), frames only


def pairs(x, gen, n):
    """n random (f_a, f_b) pairs with gaps 1..3 from videos x."""
    B, T = x.shape[:2]
    i = torch.randint(B, (n,), generator=gen)
    d = torch.randint(1, 4, (n,), generator=gen)
    t = (torch.rand(n, generator=gen) * (T - d)).long()
    return x[i, t], x[i, t + d]


def d4(a, b, gen):
    """The same random symmetry of the square torus (an optional transpose, then a rotation by a
    multiple of 90 degrees) applied to both frames of every pair. The motion statistics are
    invariant under it (the harmonic generator is symmetric in x and y and in sign); the digits'
    orientation is not: their spectral structure tensor sum |F|^2 omega omega^T has 59% of its
    trace along 43 degrees (MNIST slant), the direction every collapsed run translates along.
    Averaged over the group, the tensor is isotropic."""
    k = torch.randint(4, (len(a),), generator=gen)
    t = torch.randint(2, (len(a),), generator=gen).bool()
    out_a, out_b = a.clone(), b.clone()
    for kk in range(4):
        for tt in (False, True):
            m = (k == kk) & (t == tt)
            if m.any():
                xa, xb = (a[m].transpose(2, 3), b[m].transpose(2, 3)) if tt else (a[m], b[m])
                out_a[m], out_b[m] = torch.rot90(xa, kk, (2, 3)), torch.rot90(xb, kk, (2, 3))
    return out_a, out_b


def blur(x, sigma, w2):
    """Gaussian blur of sigma px on the torus, x (B, 1, H, W); w2 the squared frequencies."""
    if sigma <= 0:
        return x
    return torch.fft.ifft2(torch.fft.fft2(x[:, 0]) * torch.exp(-0.5 * sigma ** 2 * w2)).real[:, None]


def train_one(kind, m, x_tr, x_va, seed, steps, batch=64, lr=2e-3, normalize=False, blur0=0.0,
              whiten=False, aug_d4=False):
    torch.manual_seed(seed)
    T_ = Transport(kind, m, normalize)
    wx, wy = freq_grid()
    w2 = wx ** 2 + wy ** 2
    E = Encoder(T_.m, whiten=whiten)
    params = list(E.parameters()) + list(T_.parameters())
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(1.0, s / steps))) * 0.98 + 0.02)
    gen = torch.Generator().manual_seed(seed)
    for s in range(steps):
        a, b = pairs(x_tr, gen, batch)
        if aug_d4:
            a, b = d4(a, b, gen)
        sigma = blur0 * max(0.0, 1.0 - s / (0.5 * steps))
        loss = F.mse_loss(blur(T_(a, E(a, b)), sigma, w2), blur(b, sigma, w2))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        if (s + 1) % (steps // 5) == 0:
            E.eval()
            with torch.no_grad():
                a, b = pairs(x_va, torch.Generator().manual_seed(0), 512)
                rel = float(F.mse_loss(T_(a, E(a, b)), b) / F.mse_loss(a, b))
            E.train()
            print(f"    step {s + 1}: train {float(loss):.2e}  val recon / unmoved {rel:.3f}", flush=True)
    return E.eval(), T_.eval()


@torch.no_grad()
def probe(E, T_, x_te, seed=0):
    g = torch.Generator().manual_seed(seed)
    a, b = pairs(x_te, g, 1000)
    recon = float(F.mse_loss(T_(a, E(a, b)), b) / F.mse_loss(a, b))
    # holonomy on consecutive triples
    B, Tn = x_te.shape[:2]
    i = torch.randint(B, (1000,), generator=g)
    t = torch.randint(Tn - 2, (1000,), generator=g)
    fa, fb, fc = x_te[i, t], x_te[i, t + 1], x_te[i, t + 2]
    zab, zbc, zac = E(fa, fb), E(fb, fc), E(fa, fc)
    hol = float(((zac - zab - zbc).norm(dim=1) / zac.norm(dim=1).clamp_min(1e-6)).median())
    # equivariance: code from one digit's shift applied to other content
    f = x_te[:400, 0]
    other = x_te[400:800, 0]
    noise = F.avg_pool2d(torch.rand(400, 1, H + 2, W + 2, generator=g), 3, 1)  # smoothed noise
    noise = noise - noise.mean(dim=(2, 3), keepdim=True)
    res = {"recon": recon, "holonomy": hol}
    for name, rng in (("in", range(-8, 9)), ("out", list(range(-14, -8)) + list(range(9, 15)))):
        e_d, e_n = [], []
        vs = torch.tensor([(vx, vy) for vx in rng for vy in rng])
        sel = vs[torch.randint(len(vs), (400,), generator=g)]
        z = E(f, torus_shift(f, sel))
        for gg, acc in ((other, e_d), (noise, e_n)):
            moved, want = T_(gg, z), torus_shift(gg, sel)
            acc.append(float(((moved - want).pow(2).sum(dim=(1, 2, 3)) /
                              gg.pow(2).sum(dim=(1, 2, 3))).median()))
        res[f"eq_digit_{name}"], res[f"eq_noise_{name}"] = e_d[0], e_n[0]
        if name == "in":  # unitarity: a unitary transport keeps the norm of any content
            res["norm_noise"] = float((T_(noise, z).pow(2).sum(dim=(1, 2, 3)) /
                                       noise.pow(2).sum(dim=(1, 2, 3))).median())
    # per axis: shifts along x only and along y only (a run that learned one direction of
    # translation moves content right along it and not along the other)
    rng = [v for v in range(-8, 9) if v != 0]
    for axis in (0, 1):
        vs = torch.tensor([(v, 0) if axis == 0 else (0, v) for v in rng])
        sel = vs[torch.randint(len(vs), (400,), generator=g)]
        z = E(f, torus_shift(f, sel))
        moved, want = T_(other, z), torus_shift(other, sel)
        res[f"eq_digit_{'xy'[axis]}"] = float(((moved - want).pow(2).sum(dim=(1, 2, 3)) /
                                              other.pow(2).sum(dim=(1, 2, 3))).median())
    res.update(generator_fit(E, T_, f, g))
    return res


@torch.no_grad()
def generator_fit(E, T_, f, g, kmax=6):
    """Is the learned transport a translation, and along which directions? Fits every phase
    table to a translation, Omega_k(omega) ~ a_k . omega, by least squares on the low frequencies
    |k|, |l| <= kmax, where a digit's energy lies:
      fit_r2   per generator, the share of its low-frequency phase that is linear in omega
      fit_sv   singular values of A = [a_1 .. a_m] (2 x m), largest first, and of the code map
      disp_*   the displacement d = A z the codes realize at low frequency, for test digits moved
               by known shifts v (|v| <= 8): least-squares d ~ M v; disp_M (2 x 2) should be the
               identity and disp_r2 one when both directions of translation are learned.
    A rank-one A (fit_sv[1] ~ 0) means one direction of translation only."""
    wx, wy = freq_grid()
    k = (torch.fft.fftfreq(H) * H).abs()[:, None].expand(H, W)
    l = (torch.fft.fftfreq(W) * W).abs()[None, :].expand(H, W)
    sel = (k <= kmax) & (l <= kmax) & ~((k == 0) & (l == 0))
    X = torch.stack([wx[sel], wy[sel]], dim=1).double()  # (n, 2)
    om = T_.omega()[:, sel].T.double()  # (n, m)
    A = torch.linalg.lstsq(X, om).solution  # (2, m)
    r2 = 1 - (om - X @ A).pow(2).sum(0) / om.pow(2).sum(0).clamp_min(1e-12)
    rng = range(-8, 9)
    vs = torch.tensor([(vx, vy) for vx in rng for vy in rng])
    v = vs[torch.randint(len(vs), (f.shape[0],), generator=g)]
    d = E(f, torus_shift(f, v)).double() @ A.T  # (n, 2), (x, y) like v
    M = torch.linalg.lstsq(v.double(), d).solution.T  # d ~ M v
    r2d = 1 - (d - v.double() @ M.T).pow(2).sum() / (d - d.mean(0)).pow(2).sum().clamp_min(1e-12)
    return {"fit_r2": r2.tolist(), "fit_sv": torch.linalg.svdvals(A).tolist(),
            "disp_M": M.tolist(), "disp_r2": float(r2d)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gens", nargs="+", default=["tied", "free2", "free4"],
                   help="tied, freeM, smoothM, freenM or smoothnM (M generators; n: rescaled)")
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--n_train", type=int, default=3000)
    p.add_argument("--out", default="runs/free_transport.json")
    p.add_argument("--d4", action="store_true",
                   help="train on pairs under a random symmetry of the square torus (same for both frames)")
    p.add_argument("--whiten", action="store_true",
                   help="whiten the code over the batch (against dimensional collapse)")
    p.add_argument("--save", default="", help="keep every run's encoder and transport here (.pt)")
    p.add_argument("--blur", type=float, default=0.0,
                   help="coarse to fine: Gaussian blur (px) of the compared frames at the start")
    a = p.parse_args()
    t0 = time.time()
    x_tr = videos(True, a.n_train, 8, 11)
    x_va = videos(True, 300, 8, 12)
    x_te = videos(False, 1000, 8, TEST_SEED)
    print(f"videos drawn ({time.time() - t0:.0f} s)", flush=True)
    out = {"args": vars(a), "results": {}}
    kept = {}
    for kind in a.gens:
        base = kind.rstrip("0123456789")
        m = 2 if base == "tied" else int(kind[len(base):])
        norm = base in ("freen", "smoothn")
        for seed in a.seeds:
            print(f"{kind} seed {seed}", flush=True)
            E, T_ = train_one(base.rstrip("n") if norm else base, m, x_tr, x_va, seed, a.steps,
                              normalize=norm, blur0=a.blur, whiten=a.whiten, aug_d4=a.d4)
            r = probe(E, T_, x_te)
            out["results"][f"{kind}_s{seed}"] = r
            print("  " + "  ".join(f"{k} {v:.3g}" if isinstance(v, float) else
                                   f"{k} {np.round(v, 3).tolist()}" for k, v in r.items()), flush=True)
            if a.save:
                kept[f"{kind}_s{seed}"] = {"E": E.state_dict(), "T": T_.state_dict(),
                                           "omega": T_.omega().detach()}
                torch.save(kept, a.save)
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
    print(f"wrote {a.out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
