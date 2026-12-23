"""What a trained MET's learned transport does (moving_mnist/train.py --transport learned).

Reads the transport from a run's checkpoint and reports
  - translation_fit: the map M with sum_k (A d)_k Omega_k(omega) ~ (M d) . omega on the low
    frequencies, and its r2 (M = I and r2 = 1: translation by d);
  - on MNIST digits placed on the torus, for displacements d: the integer shift closest to
    T(d) x, and the error of T(d) x against the torus shift by d, relative to |x|.

    python scripts/transport_fit.py runs/<run> [more runs]
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from metransformer.ops import torus_shift  # noqa: E402
from metransformer.transport import LearnedTransport  # noqa: E402

DISPLACEMENTS = [(1, 0), (0, 1), (-1, 0), (0, -1), (2, 1), (-3, 2), (5, -4), (9, 7)]


def load_transport(run):
    """The learned transport of a run (best model if saved, else the last checkpoint)."""
    ck = torch.load(os.path.join(run, "checkpoint.pth"), map_location="cpu", weights_only=False)
    args = ck["args"]
    if args.get("transport") != "learned":
        raise SystemExit(f"{run}: --transport {args.get('transport')}, not learned")
    best = os.path.join(run, "best_model.pth")
    state = torch.load(best, map_location="cpu") if os.path.exists(best) else ck["model"]
    T = LearnedTransport(args["image_size"], args["image_size"], args["transport_gens"])
    T.load_state_dict({k[len("transport."):]: v for k, v in state.items()
                       if k.startswith("transport.")})
    return T.eval(), args


def digits(root, H, n=16, seed=0):
    """n MNIST test digits, each placed at a random spot of an H x H torus, values in [0, 1]."""
    from torchvision.datasets import MNIST
    ds = MNIST(root, train=False, download=False)
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n]
    x = torch.zeros(n, 1, H, H, dtype=torch.float64)
    for i, j in enumerate(idx.tolist()):
        img = torch.as_tensor(ds.data[j], dtype=torch.float64) / 255
        x[i, 0, :28, :28] = img
    return torus_shift(x, torch.randint(0, H, (n, 2), generator=g))


@torch.no_grad()
def realized_shift(T, x, d):
    """For displacement d: the integer shift s closest to T(d) x (over the whole torus), the
    error of T(d) x against shift s and against shift d, each relative to |x|."""
    H, W = x.shape[-2:]
    dd = torch.tensor([d]).expand(x.shape[0], 2)
    y = T(x.double(), dd)
    nx = x.pow(2).sum().sqrt()
    best = None
    for sx in range(-W // 2, W // 2):
        for sy in range(-H // 2, H // 2):
            e = float((y - torus_shift(x, torch.tensor([[sx, sy]]).expand(x.shape[0], 2)))
                      .pow(2).sum().sqrt() / nx)
            if best is None or e < best[0]:
                best = (e, (sx, sy))
    e_d = float((y - torus_shift(x, dd)).pow(2).sum().sqrt() / nx)
    return {"d": list(d), "closest_shift": list(best[1]), "err_closest": best[0], "err_d": e_d}


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("runs", nargs="+")
    p.add_argument("--root", default="data")
    p.add_argument("--out", default=None, help="JSON with every run's numbers")
    a = p.parse_args()
    res = {}
    for run in a.runs:
        T, args = load_transport(run)
        T = T.double()
        fit = T.translation_fit()
        x = digits(a.root, args["image_size"])
        shifts = [realized_shift(T, x, d) for d in DISPLACEMENTS]
        res[run] = {"translation_fit": fit, "shifts": shifts}
        M = fit["M"]
        print(f"{run}: M = [[{M[0][0]:+.3f} {M[0][1]:+.3f}] [{M[1][0]:+.3f} {M[1][1]:+.3f}]]"
              f"  r2 {fit['r2']:.3f}")
        for s in shifts:
            print(f"   d {tuple(s['d'])!s:>9} -> closest shift {tuple(s['closest_shift'])!s:>9} "
                  f"(err {s['err_closest']:.3f}),  err vs shift d {s['err_d']:.3f}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
