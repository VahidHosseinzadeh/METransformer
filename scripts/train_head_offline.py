"""Train a velocity head offline on paths a trained MET's lift measures, and attach it to that
MET without touching the network: location and shape are trained apart.

    python -m scripts.train_head_offline --run runs/met_h6_tok_ms1 --seq_len 45 --n_train 20000 \
        --out runs/met_h6_tok_ms1/head_L45.pth

Training videos come from the run's own data configuration (MNIST training digits, a seed apart
from training's) at --seq_len frames; the run's lift (e.g. the beam) measures every slot's
velocities on the whole video, in hindsight; a TokenHead learns them by teacher-forced
cross-entropy over all steps. The dataset's velocities are never read. The head is saved as a
state dict for MET's `dynamics`; scripts/eval_dynamics.py --head <file> scores the run with it.
Validation: exact share of slot paths after H steps on held-out measured sequences.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from metransformer.dynamics import AttnTokenHead, OscTokenHead, TokenHead, integer_steps
from moving_mnist.data import make_dataset
from moving_mnist.train import data_kwargs
from scripts.eval_paths import load


@torch.no_grad()
def measure(model, args, train, seq_len, seed, n, device, batch=100):
    """n videos of seq_len frames -> the lift's velocities (n, K, seq_len, 2) int8 (CPU)."""
    ds = make_dataset(args.root, train, seq_len, args.input_frames, random=False, seed=seed,
                      **data_kwargs(args))
    ds.reset_rng()
    out, t0 = [], time.time()
    for s in range(0, n, batch):
        x = torch.stack([ds[i][0] for i in range(s, min(n, s + batch))]).to(device)  # frames only
        out.append(model.lift(x)[2].to(torch.int8).cpu())
        if (s // batch) % 5 == 0:
            print(f"  measured {s + len(x)}/{n} {'train' if train else 'val'} videos "
                  f"({time.time() - t0:.0f} s)", flush=True)
    return torch.cat(out)


def exact_shares(head, U, ctx, horizons, torus):
    """U (n, K, T, 2) measured -> share of slot paths exactly right after each horizon, the head
    reading the first ctx velocities and decoding greedily."""
    n_fut = max(horizons)
    fut = head(U[:, :, :ctx].float(), n_fut, torus)[1]
    err = (integer_steps(fut).cumsum(2) - U[:, :, ctx:ctx + n_fut].long().cumsum(2)).abs().sum(-1)
    return {h: float((err[:, :, h - 1] == 0).float().mean()) for h in horizons}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--seq_len", type=int, default=45, help="training video length (context incl.)")
    p.add_argument("--n_train", type=int, default=20000)
    p.add_argument("--n_val", type=int, default=2000)
    p.add_argument("--kind", choices=["token", "attn", "osctok"], default="token")
    p.add_argument("--state", type=int, default=128,
                   help="GRU state (token, osctok) or width (attn)")
    p.add_argument("--max_lag", type=int, default=64,
                   help="attn: lags from max_lag - 1 on share one bias; 4 keeps only short lags, "
                        "so a repeat must be found by content (it interpolates between periods)")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--data_seed", type=int, default=1001, help="training videos (val: +1)")
    p.add_argument("--out", required=True, help="the head's state dict (.pth); a .json beside it")
    p.add_argument("--lift", default=None, choices=["track", "beam"],
                   help="measure with this slot tracker instead of the run's (parameter free)")
    p.add_argument("--measure_only", action="store_true",
                   help="measure (and cache) the velocities, train nothing")
    p.add_argument("--mix_cache", nargs="+", default=[],
                   help="caches of other motion families (written by --measure_only) whose training "
                        "and validation paths are added to this run's")
    p.add_argument("--cache", default=None,
                   help="a .pt file for the measured velocities: written after measuring, reused "
                        "if present with the same run config, lengths and counts")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    model, args = load(a.run, dev)
    if a.lift:
        if getattr(model.lift, "velocity", None) not in ("track", "pair", "beam"):
            raise SystemExit("--lift needs a MET run whose lift measures slot paths")
        model.lift.velocity = a.lift
    T = args.input_frames
    torus = (args.image_size, args.image_size)
    t0 = time.time()
    key = {"data": {k: (list(v) if isinstance(v, tuple) else v) for k, v in data_kwargs(args).items()
                    if k != "harmonic"}, "harmonic": str(data_kwargs(args).get("harmonic")),
           "lift": [a.lift or args.velocity, getattr(args, "beam_width", 8)], "seq_len": a.seq_len,
           "n_train": a.n_train, "n_val": a.n_val, "data_seed": a.data_seed}
    if a.cache and os.path.exists(a.cache) and torch.load(a.cache)["key"] == key:
        U_tr, U_va = torch.load(a.cache)["U"]
        print(f"measured velocities from {a.cache}", flush=True)
    else:
        U_tr = measure(model, args, True, a.seq_len, a.data_seed, a.n_train, dev)
        U_va = measure(model, args, True, a.seq_len, a.data_seed + 1, a.n_val, dev)
        if a.cache:
            torch.save({"key": key, "U": (U_tr, U_va)}, a.cache)
    print(f"measured in {time.time() - t0:.0f} s: train {tuple(U_tr.shape)}, val {tuple(U_va.shape)}",
          flush=True)
    if a.measure_only:
        return
    for f in a.mix_cache:  # other motion families, measured alike
        V_tr, V_va = torch.load(f)["U"]
        if V_tr.shape[1:] != U_tr.shape[1:]:
            raise SystemExit(f"{f}: paths of shape {tuple(V_tr.shape[1:])}, not {tuple(U_tr.shape[1:])}")
        U_tr, U_va = torch.cat([U_tr, V_tr]), torch.cat([U_va, V_va])
        print(f"added {f}: train {tuple(U_tr.shape)}, val {tuple(U_va.shape)}", flush=True)
    U_tr, U_va = U_tr.to(dev), U_va.to(dev)

    torch.manual_seed(a.seed)
    head = {"token": lambda: TokenHead(a.state),
            "attn": lambda: AttnTokenHead(a.state, 3, max_lag=a.max_lag),
            "osctok": lambda: OscTokenHead(a.state, 4)}[a.kind]().to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=a.lr)
    per_epoch = max(1, len(U_tr) // a.batch)
    total = a.epochs * per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))) * 0.99 + 0.01)
    horizons = [h for h in (1, 5, 10, 20, 30) if T + h <= a.seq_len]
    best, best_state, curve = -1.0, None, []
    for ep in range(a.epochs):
        if hasattr(head, "set_progress"):  # a curriculum over the training horizon
            head.set_progress(ep / a.epochs)
        head.train()
        perm = torch.randperm(len(U_tr), device=dev)
        for i in range(per_epoch):
            loss = head.loss(U_tr[perm[i * a.batch:(i + 1) * a.batch]].float(), torus)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
        head.eval()
        with torch.no_grad():
            val_loss = float(head.loss(U_va.float(), torus))
            ex = exact_shares(head, U_va, T, horizons, torus)
        score = float(np.mean(list(ex.values())))
        curve.append({"epoch": ep + 1, "val_loss": val_loss, **{f"exact_H{h}": v for h, v in ex.items()}})
        print(f"epoch {ep + 1:3d}  val CE {val_loss:.4f}  exact " +
              " / ".join(f"H{h} {100 * v:.1f}%" for h, v in ex.items()), flush=True)
        if score > best:
            best, best_state = score, {k: v.detach().clone() for k, v in head.state_dict().items()}
    torch.save(best_state, a.out)
    meta = {"run": a.run, "args": vars(a), "best_mean_exact": best, "curve": curve,
            "seconds": time.time() - t0}
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(meta, f, indent=1)
    print(f"wrote {a.out} (best mean exact {100 * best:.1f}%, {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
