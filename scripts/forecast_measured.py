"""Step 1: forecast velocities measured from the frames and render them with a trained MET core.

    python -m scripts.forecast_measured --run runs/met_ms1 --out runs/forecast_measured.json

One-digit harmonic Moving MNIST (drift + rounded sinusoid per axis, |v| <= 4, periods 12-30
frames) whose velocities keep evolving after the 15 context frames. The velocities are measured
from the frames by frame-pair phase correlation, exact for one rigid digit on the torus (checked
here: every frame is rebuilt exactly from frame 0 moved along the measured path); the dataset's
velocities are never read. A GRU velocity head (metransformer/dynamics.py) is trained on the
measured velocity sequences of training videos: teacher forced one step ahead in the context and
open loop over the 10 rollout steps, smooth L1 on velocity. Test (MNIST test digits): the
position error in px against the paths measured on the true future frames after H = 10, 20, 30
steps (H > 10 was never trained), the same with a constant camera pan added to the test videos,
and the frame MSE when the MET core renders the rollout along each path (see render).
Arms: frozen (the last measured velocity), head 'du' (increments only: exactly pan equivariant),
head 'du_u' (increments and velocities), measured (the true future frames' paths: the ceiling),
with --heads osc the LTA-style OscillatorHead (a GRU encoder infers a latent and a rotation per
block; the rollout applies the rotation j times), with --heads token the TokenHead (increments as
tokens, cross-entropy, greedy argmax decoding). exact_H: the share of test sequences whose
rounded forecast position equals the measured one after H steps (what frame MSE rewards).
"""
import os
import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

from metransformer.dynamics import (AttnTokenHead, OscillatorHead, OscTokenHead, TokenHead,
                                    VelocityDynamicsHead,
                                    integer_steps)
from metransformer.ops import torus_shift
from metransformer.phase_correlation import PhaseCorrelation
from moving_mnist.data import TEST_SEED, make_dataset
from scripts.eval_paths import load

HARMONIC = dict(v_range=4, motion_mode="harmonic", freeze=False, num_digits=1)
# MELSTM's protocol at the same speeds: piecewise-constant velocities, frozen after the context
FROZEN = dict(v_range=4, motion_mode="piecewise", freeze=True, num_digits=1)
CTX, TRAIN_FUT, HORIZONS = 15, 10, (10, 20, 30)
_PC = PhaseCorrelation(1)


def measure(x):
    """Frames (B, T, 1, H, W) -> velocities (B, T, 2) int64 by frame-pair phase correlation;
    U[:, t] is the displacement from frame t-1 to t, U[:, 0] = 0."""
    B, T = x.shape[:2]
    a = x[:, :-1].reshape(B * (T - 1), *x.shape[2:])
    b = x[:, 1:].reshape(B * (T - 1), *x.shape[2:])
    U = torch.zeros(B, T, 2, dtype=torch.long)
    U[:, 1:] = _PC(a, b)[0][:, 0].view(B, T - 1, 2)
    return U


def pan(x, v):
    """Add a camera pan of constant velocity v = (dx, dy) px/frame: frame t moves by t*v."""
    B, T = x.shape[:2]
    d = torch.arange(T)[:, None] * torch.tensor(v)[None]
    return torus_shift(x, d[None].expand(B, T, 2))


def draw(train, seq_len, seed, n, keep=0, pan_v=None, chunk=500, period=None, frozen=False):
    """The first n sequences of a fixed harmonic stream (frozen: MELSTM-style motion) ->
    measured velocities (n, T, 2), the same for the panned videos (or None), and the first
    `keep` sequences' frames."""
    if frozen:
        ds = make_dataset("data", train, seq_len, CTX, random=False, seed=seed, **FROZEN)
    else:
        ds = make_dataset("data", train, seq_len, CTX, random=False, seed=seed, **HARMONIC,
                          harmonic=dict(period=tuple(period)) if period else None)
    ds.reset_rng()
    Us, Ups, kept, worst = [], [], [], 0.0
    for s in range(0, n, chunk):
        x = torch.stack([ds[i][0] for i in range(min(chunk, n - s))])  # frames only
        U = measure(x)
        rebuilt = torus_shift(x[:, :1].expand_as(x), U.cumsum(1))
        worst = max(worst, float((rebuilt - x).pow(2).mean(dim=(1, 2, 3, 4)).max()))
        Us.append(U)
        if pan_v is not None:
            Ups.append(measure(pan(x, pan_v)))
        if sum(len(k) for k in kept) < keep:
            kept.append(x[:keep - sum(len(k) for k in kept)])
    print(f"  drew {n} {'train' if train else 'test'} sequences of {seq_len} frames (seed {seed}); "
          f"worst rebuild MSE along the measured paths {worst:.1e}", flush=True)
    if worst > 1e-10:
        raise RuntimeError("frame-pair phase correlation is not exact on these sequences")
    return torch.cat(Us), (torch.cat(Ups) if Ups else None), (torch.cat(kept) if kept else None)


def head_loss(head, U):
    """U (B, T >= CTX + TRAIN_FUT, 2) measured -> smooth L1 of the one-step context forecasts and
    the open-loop rollout forecasts against the measured velocities, mean over all steps; a head
    with its own loss (TokenHead: teacher-forced cross-entropy over all steps) uses that."""
    U = U[:, None]
    if hasattr(head, "loss"):
        return head.loss(U[:, :, :CTX + TRAIN_FUT])
    ctx, fut = head(U[:, :, :CTX], TRAIN_FUT)
    pred = torch.cat([ctx, fut], dim=2)
    target = U[:, :, 2:CTX + TRAIN_FUT].float()
    return F.smooth_l1_loss(pred, target)


HEADS = {"gru_du": lambda: VelocityDynamicsHead(32, "du"),
         "gru_du_u": lambda: VelocityDynamicsHead(32, "du_u"),
         "osc": lambda: OscillatorHead(32, 4),
         "token": lambda: TokenHead(32),
         "token64": lambda: TokenHead(64),
         "token128": lambda: TokenHead(128),
         "attn": lambda: AttnTokenHead(64, 3),
         # lags 0..2 keep their own bias, longer lags share one: the period lag cannot be
         # singled out by position, so a repeat must be found by content (an induction head)
         "attn_short": lambda: AttnTokenHead(64, 3, max_lag=4),
         "osctok": lambda: OscTokenHead(128, 4)}
LEGACY = {"gru_du": "head_du", "gru_du_u": "head_du_u"}  # arm names of the first run


def train_head(kind, U_train, U_val, seed, epochs=40, batch=256, lr=3e-3):
    torch.manual_seed(seed)
    head = HEADS[kind]()
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    per_epoch = len(U_train) // batch
    total = epochs * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))) * 0.99 + 0.01)
    best, best_state, curve = float("inf"), None, []
    for ep in range(epochs):
        if hasattr(head, "set_progress"):  # a curriculum over the training horizon
            head.set_progress(ep / epochs)
        head.train()
        perm = torch.randperm(len(U_train))
        for i in range(per_epoch):
            loss = head_loss(head, U_train[perm[i * batch:(i + 1) * batch]])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
        head.eval()
        with torch.no_grad():
            val = float(head_loss(head, U_val))
        curve.append(val)
        if val < best:
            best, best_state = val, {k: v.clone() for k, v in head.state_dict().items()}
    head.load_state_dict(best_state)
    return head.eval(), best, curve


def px_errors(fut, U_fut):
    """Forecasts (B, n, 2) and the measured future velocities (B, n, 2) -> (B, n) distance in px
    between the positions after each step, the forecast rounded as it is rendered."""
    return (integer_steps(fut).cumsum(1) - U_fut.cumsum(1)).float().norm(dim=-1)


@torch.no_grad()
def render(model, ctx, U_ctx, steps):
    """MET's rollout along a given path of the digit. ctx (B, T, 1, H, W); U_ctx (B, T, 2) the
    context velocities; steps (B, n, 2) integer displacements past the context -> (B, n, 1, H, W).

    met_ms1 was trained with two slots, and with one it draws the ink too bright (0.995 for a
    true 0.90: MSE 4.4e-3 along the measured path), so a second slot stands still (path 0): it
    holds no digit, and along the measured path the rendering is exact (MSE 1e-8)."""
    B, T = ctx.shape[:2]
    still = lambda v: torch.stack([v, torch.zeros_like(v)], dim=1)
    P, steps = still(U_ctx).cumsum(2), still(steps)
    h, caches = model.transformer(model.tokens(ctx, P))
    y, Pt, preds = h.view(B, 2, T, *h.shape[2:])[:, :, -1], P[:, :, -1], []
    for j in range(steps.shape[2]):
        Pt = Pt + steps[:, :, j]
        frame = model.read(y, Pt)
        preds.append(frame)
        if j + 1 < steps.shape[2]:
            h, caches = model.transformer(model.tokens(frame[:, None], Pt[:, :, None]), caches, T + j)
            y = h.view(B, 2, *h.shape[2:])
    return torch.stack(preds, dim=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", default="runs/met_ms1", help="the MET checkpoint that renders")
    p.add_argument("--out", default="runs/forecast_measured.json")
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--n_test", type=int, default=2000)
    p.add_argument("--n_render", type=int, default=300)
    p.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    p.add_argument("--pan", type=int, nargs=2, default=[2, -1])
    p.add_argument("--heads", nargs="+", default=["gru_du", "gru_du_u"], choices=list(HEADS))
    p.add_argument("--cache", default=None, help="a .pt file: the drawn data, reused if present")
    p.add_argument("--period", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                   help="harmonic periods in frames (default: the generator's 12 30)")
    p.add_argument("--test_period", type=int, nargs=2, default=None, metavar=("LO", "HI"),
                   help="periods of the test videos (default: --period): generalization")
    p.add_argument("--train_future", type=int, default=10,
                   help="future steps of the training sequences the heads learn from")
    p.add_argument("--period_set", type=int, nargs="+", default=None,
                   help="train (and validate) on these periods only, an equal share each, e.g. "
                        "with interior periods held out (interpolation); overrides --period")
    p.add_argument("--by_period", action="store_true",
                   help="also test every head on single-period test sets, one per period of "
                        "the test range (a choice of test videos: no labels are read)")
    p.add_argument("--n_per_period", type=int, default=300)
    p.add_argument("--mix_frozen", type=float, default=0.0,
                   help="share of the training and validation videos with MELSTM-style motion "
                        "(piecewise constant, frozen after the context), the rest harmonic")
    p.add_argument("--test_frozen", action="store_true",
                   help="also score every head on frozen-after-context test videos, where the "
                        "exact continuation is the frozen one")
    p.add_argument("--save_heads", default=None,
                   help="a directory: save every trained head's state dict there")
    a = p.parse_args()
    global TRAIN_FUT
    TRAIN_FUT = a.train_future
    torch.set_num_threads(max(1, torch.get_num_threads()))
    t0 = time.time()
    n_fut = max(HORIZONS)
    key = (a.n_train, a.n_val, a.n_test, a.n_render, tuple(a.pan))
    if a.period:
        key = key + (tuple(a.period),)
    if a.train_future != 10:
        key = key + (("train_future", a.train_future),)
    if a.test_period:
        key = key + (("test_period", tuple(a.test_period)),)
    if a.period_set:
        key = key + (("period_set", tuple(a.period_set)),)
    if a.mix_frozen:
        key = key + (("mix_frozen", a.mix_frozen),)
    if a.cache and os.path.exists(a.cache) and torch.load(a.cache)["key"] == key:
        U_train, U_val, U_test, U_pan, x_test = torch.load(a.cache)["data"]
        print(f"  data from {a.cache}", flush=True)
    else:
        if a.period_set:  # an equal share per period, a separate stream each
            k = len(a.period_set)
            U_train = torch.cat([draw(True, CTX + TRAIN_FUT, 1 + 100 * q, a.n_train // k,
                                      period=(q, q))[0] for q in a.period_set])
            U_val = torch.cat([draw(True, CTX + TRAIN_FUT, 2 + 100 * q, a.n_val // k,
                                    period=(q, q))[0] for q in a.period_set])
        else:
            U_train = draw(True, CTX + TRAIN_FUT, 1, a.n_train, period=a.period)[0]
            U_val = draw(True, CTX + TRAIN_FUT, 2, a.n_val, period=a.period)[0]
        if a.mix_frozen:  # replace a share by frozen-after-context videos
            nt, nv = int(a.n_train * a.mix_frozen), int(a.n_val * a.mix_frozen)
            U_train = torch.cat([U_train[:a.n_train - nt],
                                 draw(True, CTX + TRAIN_FUT, 3, nt, frozen=True)[0]])
            U_val = torch.cat([U_val[:a.n_val - nv],
                               draw(True, CTX + TRAIN_FUT, 4, nv, frozen=True)[0]])
        U_test, U_pan, x_test = draw(False, CTX + n_fut, TEST_SEED, a.n_test, keep=a.n_render,
                                     pan_v=tuple(a.pan), period=a.test_period or a.period)
        if a.cache:
            torch.save({"key": key, "data": (U_train, U_val, U_test, U_pan, x_test)}, a.cache)
    ctx_U, fut_U = U_test[:, :CTX], U_test[:, CTX:]
    U_frozen = (draw(False, CTX + n_fut, TEST_SEED + 7, a.n_test, frozen=True)[0]
                if a.test_frozen else None)
    per_period = {}
    if a.by_period:
        lo, hi = a.test_period or a.period or (12, 30)
        for q in range(lo, hi + 1):
            per_period[q] = draw(False, CTX + n_fut, TEST_SEED + 1000 + q, a.n_per_period,
                                 period=(q, q))[0]

    res = {"setup": {**HARMONIC, "period": a.period or [12, 30], "period_set": a.period_set,
                     "mix_frozen": a.mix_frozen, "test_frozen": a.test_frozen,
                     "test_period": a.test_period or a.period or [12, 30], "image_size": 36,
                     "context": CTX, "train_future": TRAIN_FUT,
                     "horizons": HORIZONS, "n_train": a.n_train, "n_test": a.n_test,
                     "n_render": a.n_render, "pan": a.pan, "run": a.run}, "arms": {}}

    def score(name, fut, fut_pan=None, extra=None):
        e = px_errors(fut, fut_U)
        r = {f"px_H{H}": float(e[:, H - 1].mean()) for H in HORIZONS}
        r.update({f"px_H{H}_median": float(e[:, H - 1].median()) for H in HORIZONS})
        r.update({f"exact_H{H}": float((e[:, H - 1] == 0).float().mean()) for H in (1, 2, 5) + HORIZONS})
        if fut_pan is not None:
            ep = px_errors(fut_pan, U_pan[:, CTX:])
            r.update({f"pan_px_H{H}": float(ep[:, H - 1].mean()) for H in HORIZONS})
        r.update(extra or {})
        res["arms"][name] = r
        print(f"  {name:12s} px " + " / ".join(f"{r[f'px_H{H}']:.2f}" for H in HORIZONS)
              + ("   with pan " + " / ".join(f"{r[f'pan_px_H{H}']:.2f}" for H in HORIZONS)
                 if fut_pan is not None else "")
              + "   exact " + " / ".join(f"{100 * r[f'exact_H{H}']:.0f}%" for H in (1, 2, 5) + HORIZONS),
              flush=True)
        return fut

    futs = {}
    print("position error (mean px after H = 10 / 20 / 30 steps):", flush=True)
    futs["frozen"] = score("frozen", ctx_U[:, -1:].float().expand(-1, n_fut, -1),
                           U_pan[:, CTX - 1:CTX].float().expand(-1, n_fut, -1))
    futs["measured"] = score("measured", fut_U.float(), U_pan[:, CTX:].float())
    names = {k: LEGACY.get(k, k) for k in a.heads}
    for kind in a.heads:
        for seed in a.seeds:
            head, val, curve = train_head(kind, U_train, U_val, seed)
            with torch.no_grad():
                fut = head(ctx_U[:, None], n_fut)[1][:, 0]
                fut_pan = head(U_pan[:, None, :CTX], n_fut)[1][:, 0]
            name = f"{names[kind]}_s{seed}"
            futs[name] = score(name, fut, fut_pan, {"val_loss": val, "val_curve": curve})
            if a.save_heads:
                os.makedirs(a.save_heads, exist_ok=True)
                torch.save(head.state_dict(), os.path.join(a.save_heads, f"{name}.pth"))
            if U_frozen is not None:
                with torch.no_grad():
                    e = px_errors(head(U_frozen[:, None, :CTX], n_fut)[1][:, 0], U_frozen[:, CTX:])
                fz = {f"exact_H{H}": float((e[:, H - 1] == 0).float().mean())
                      for H in (1, 5) + HORIZONS}
                res.setdefault("frozen_test", {})[name] = fz
                print("    frozen-after-context test videos, exact at H=1/5/10/20/30: " + " / ".join(
                    f"{100 * fz[f'exact_H{H}']:.1f}%" for H in (1, 5) + HORIZONS), flush=True)
            if per_period:
                bp = {}
                with torch.no_grad():
                    for q, Uq in per_period.items():
                        e = px_errors(head(Uq[:, None, :CTX], n_fut)[1][:, 0], Uq[:, CTX:])
                        bp[q] = {f"exact_H{H}": float((e[:, H - 1] == 0).float().mean())
                                 for H in (1, 5) + HORIZONS}
                res.setdefault("by_period", {})[name] = bp
                print("    exact H=30 by period: " + "  ".join(
                    f"{q}:{100 * r['exact_H30']:.0f}%" for q, r in bp.items()), flush=True)
    for kind in a.heads:
        runs = [res["arms"][f"{names[kind]}_s{s}"] for s in a.seeds]
        keys = [k for k in runs[0] if k.startswith(("px", "pan", "exact"))]
        res["arms"][f"{names[kind]}_mean"] = {k: float(np.mean([r[k] for r in runs])) for k in keys}
        res["arms"][f"{names[kind]}_sd"] = {k: float(np.std([r[k] for r in runs])) for k in keys}

    n = a.n_render
    if n == 0:
        res["seconds"] = time.time() - t0
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        print(f"wrote {a.out} ({res['seconds']:.0f} s)")
        return
    model, _ = load(a.run, torch.device("cpu"))
    x, cU = x_test[:n], ctx_U[:n]
    print(f"frame MSE, {n} test sequences rendered by {a.run}:", flush=True)
    for name in ["frozen", "measured"] + [f"{names[k]}_s{a.seeds[0]}" for k in a.heads]:
        steps = integer_steps(futs[name][:n])
        preds = []
        for s in range(0, n, 50):
            preds.append(render(model, x[s:s + 50, :CTX], cU[s:s + 50], steps[s:s + 50]))
        err = (torch.cat(preds) - x[:, CTX:]).pow(2).mean(dim=(2, 3, 4))  # (n, n_fut)
        r = {f"mse_H{H}": float(err[:, :H].mean()) for H in HORIZONS}
        r.update({f"mse_H{H}_median": float(err[:, :H].mean(1).median()) for H in HORIZONS})
        r.update({f"lost_H{H}": float((err[:, :H].mean(1) > 1e-2).float().mean()) for H in HORIZONS})
        res["arms"][name].update(r)
        print(f"  {name:12s} MSE " + " / ".join(f"{r[f'mse_H{H}']:.2e}" for H in HORIZONS)
              + "   lost " + " / ".join(f"{100 * r[f'lost_H{H}']:.1f}%" for H in HORIZONS), flush=True)
    res["seconds"] = time.time() - t0
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {a.out} ({res['seconds']:.0f} s)")


if __name__ == "__main__":
    main()
