"""Score a run on long rollouts of its own data: deployable, under a camera pan, and for MET the
frozen and measured-path rollouts.

    python -m scripts.eval_dynamics --run runs/met_h6_tok_ms1 --n 2000 --horizon 30

The test sequences come from the run's data configuration (e.g. harmonic, velocities evolving
after the context), MNIST test digits, seed 123, the context plus `horizon` frames. Rollouts:
  default      the model's own rollout from the context alone: frozen velocities for MET without
               a velocity head, the head's forecasts with one, the plain transformer's
  default_pan  the same on the test videos with a constant camera pan added (--pan), scored
               against the panned frames: equal to default if the model is pan equivariant
  frozen       MET with a head: the last context velocity instead of the forecasts
  measured     MET: the velocities the lift measures on the true future frames (path ceiling)
Frame MSE per horizon window, median and lost share (window MSE > 1e-2); for MET the position
error in px of the forecast or frozen paths against the paths measured on the true frames (one
lift pass over the whole sequence, so the slots correspond; the head reads its context part),
and exact_H, the share of slot paths exactly right after H steps. The dataset's velocities are
never read.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from metransformer.dynamics import HeadEnsemble, head_from_state, integer_steps
from metransformer.ops import torus_shift
from moving_mnist.data import TEST_SEED, make_dataset
from moving_mnist.train import data_kwargs
from scripts.eval_paths import load


def pan(x, v):
    """Frame t moves by t * v (a camera pan of constant velocity v = (dx, dy) px per frame)."""
    B, T = x.shape[:2]
    d = (torch.arange(T, device=x.device)[:, None] * torch.tensor(v, device=x.device)[None])
    return torus_shift(x, d[None].expand(B, T, 2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--horizon", type=int, default=30)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--pan", type=int, nargs=2, default=[2, -1])
    p.add_argument("--head", nargs="+", default=None,
                   help="a TokenHead state dict (scripts/train_head_offline.py) to use as the "
                        "model's velocity head, replacing its own or adding one; several "
                        "attention heads are decoded together (HeadEnsemble)")
    p.add_argument("--lift", default=None, choices=["track", "beam"],
                   help="replace the run's slot tracker at test time (parameter free, no retraining): "
                        "beam measures the paths as scripts/train_head_offline.py's training data")
    p.add_argument("--data_from", default=None,
                   help="another run whose data configuration gives the test videos (e.g. score a "
                        "core trained on one motion family on another)")
    p.add_argument("--out", default=None,
                   help="default: <run>/dynamics_eval.json (with --head: dynamics_eval_<head>.json)")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    model, args = load(a.run, dev)
    if a.lift:
        if getattr(model.lift, "velocity", None) not in ("track", "pair", "beam"):
            raise SystemExit("--lift needs a MET run whose lift measures slot paths")
        model.lift.velocity = a.lift
    if a.head:
        if getattr(model.lift, "velocity", None) not in ("track", "pair", "beam"):
            raise SystemExit("--head needs a MET run whose lift measures slot paths")
        heads = [head_from_state(torch.load(f, map_location="cpu")) for f in a.head]
        head = heads[0] if len(heads) == 1 else HeadEnsemble(heads)
        model.dynamics = head.to(dev).eval()
    T, n_fut = args.input_frames, a.horizon
    windows = [h for h in (10, 20, 30, 50) if h <= n_fut] or [n_fut]
    data_args = load(a.data_from, torch.device("cpu"))[1] if a.data_from else args
    ds = make_dataset(args.root, False, T + n_fut, T, random=False, seed=TEST_SEED,
                      **data_kwargs(data_args))
    ds.reset_rng()
    head = getattr(model, "dynamics", None) is not None
    motion = getattr(model.lift, "velocity", None) in ("track", "pair", "beam")
    arms = ["default", "default_pan"] + (["frozen"] if head else []) + (["measured"] if motion else [])
    err = {k: [] for k in arms}
    px = {k: [] for k in (["default"] + (["frozen"] if head else []))} if motion else {}
    t0 = time.time()
    for s in range(0, a.n, a.batch):
        x = torch.stack([ds[i][0] for i in range(min(a.batch, a.n - s))]).to(dev)  # frames only
        ctx, tgt = x[:, :T], x[:, T:]
        with torch.no_grad():
            for arm in arms:
                if arm == "measured":
                    d = model(ctx, n_fut, future=tgt)[0] - tgt
                elif arm == "default_pan":
                    xp = pan(x, a.pan)
                    d = model(xp[:, :T], n_fut)[0] - xp[:, T:]
                elif arm == "frozen":
                    d = model(ctx, n_fut, rollout="frozen")[0] - tgt
                else:
                    d = model(ctx, n_fut)[0] - tgt
                err[arm].append(d.pow(2).mean(dim=(2, 3, 4)).cpu())
            # paths: one lift pass over the whole sequence; the head reads its context part
            if px:
                U_full = model.lift(x)[2]
                fut_meas = U_full[:, :, T:].cumsum(2)
            for arm in px:
                if arm == "frozen" or not head:
                    steps = U_full[:, :, T - 1:T].expand(-1, -1, n_fut, -1)
                else:
                    torus = (x.shape[-1], x.shape[-2])
                    steps = integer_steps(model.dynamics(U_full[:, :, :T], n_fut, torus)[1])
                px[arm].append((steps.cumsum(2) - fut_meas).float().norm(dim=-1).cpu())
        print(f"  {s + len(x)}/{a.n} ({time.time() - t0:.0f} s)", flush=True)

    res = {"run": a.run, "n": a.n, "horizon": n_fut, "pan": a.pan, "arms": {}}
    for arm in arms:
        e = torch.cat(err[arm]).numpy()
        r = {}
        for h in windows:
            w = e[:, :h].mean(1)
            r.update({f"mse_H{h}": float(w.mean()), f"mse_H{h}_median": float(np.median(w)),
                      f"lost_H{h}": float((w > 1e-2).mean())})
        r["mse_per_frame"] = e.mean(0).tolist()
        if arm in px:
            d = torch.cat(px[arm]).numpy()  # (n, K, n_fut) per slot
            r.update({f"px_H{h}": float(d[:, :, h - 1].mean()) for h in windows})
            r.update({f"exact_H{h}": float((d[:, :, h - 1] == 0).mean()) for h in (1, 5) + tuple(windows)})
        res["arms"][arm] = r
        print(f"{arm:13s} " + "  ".join(f"H{h}: MSE {r[f'mse_H{h}']:.2e} (median {r[f'mse_H{h}_median']:.1e}, "
                                        f"lost {100 * r[f'lost_H{h}']:.1f}%)" for h in windows)
              + ("  px " + " / ".join(f"{r[f'px_H{h}']:.2f}" for h in windows)
                 + "  exact " + " / ".join(f"{100 * r[f'exact_H{h}']:.0f}%" for h in (1, 5) + tuple(windows))
                 if arm in px else ""), flush=True)
    name = ("dynamics_eval_" + "+".join(os.path.splitext(os.path.basename(f))[0] for f in a.head)
            if a.head else "dynamics_eval")
    if a.data_from:
        name += "_on_" + os.path.basename(os.path.normpath(a.data_from))
    if a.lift:
        name += "_" + a.lift
    out = a.out or os.path.join(a.run, name + ".json")
    res["head"], res["data_from"], res["lift"] = a.head, a.data_from, a.lift
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out} ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
