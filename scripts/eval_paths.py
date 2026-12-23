"""One checkpoint, several sources of slot paths over the context, on (rotating) test sequences.

    python -m scripts.eval_paths --run runs/vit_oracle_rot5ep_ms1 --rotation 2 5 --n 500 \
        --paths oracle track beam model_beam --device cuda

Paths: own (the checkpoint's velocity model), oracle (the dataset's velocities), track (MET's
tracker), beam (the min-template beam lift), model_beam (beam scored by the network's own context
predictions, scripts/model_beam.py), from (the own paths of the run given by --paths_from, e.g. a
learned velocity model's paths rendered by a core trained with the true velocities). Prints MSE over the 10 predicted frames, lost share, and the
velocity accuracy of the paths (all steps, and the pair at the boundary).
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from metransformer.lift import MotionLift
from moving_mnist.data import TEST_SEED, fixed_set, make_dataset
from moving_mnist.train import build_model
from moving_mnist.velocity_metrics import velocity_matches
from scripts.model_beam import model_beam


class Given(nn.Module):
    def __init__(self, K):
        super().__init__()
        self.n_slots, self.U = K, None

    def forward(self, x, gt_motion=None):
        return self.U.cumsum(2), self.U[:, :, -1], self.U


def load(run, device):
    path = os.path.join(run, "results.json")
    if os.path.exists(path):
        args = argparse.Namespace(**json.load(open(path))["args"])
        state = torch.load(os.path.join(run, "best_model.pth"), map_location="cpu")
    else:  # a run still training: its last epoch checkpoint
        ck = torch.load(os.path.join(run, "checkpoint.pth"), map_location="cpu", weights_only=False)
        args, state = argparse.Namespace(**ck["args"]), ck["model"]
    model = build_model(args)
    model.load_state_dict(state)
    return model.to(device).eval(), args


def pair_right(U, motion):
    T = U.shape[2]
    p, m = U[:, :, -1].cpu(), motion[:, T - 2].long().cpu()
    eq = lambda a, b: (a == b).all(dim=-1)
    return ((eq(p[:, 0], m[:, 0]) & eq(p[:, 1], m[:, 1])) | (eq(p[:, 0], m[:, 1]) & eq(p[:, 1], m[:, 0])))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--rotation", type=float, nargs=2, default=None)
    p.add_argument("--n", type=int, default=500)
    p.add_argument("--batch", type=int, default=50)
    p.add_argument("--paths", nargs="+", default=["own", "oracle", "track", "beam", "model_beam"])
    p.add_argument("--beam_width", type=int, default=4)
    p.add_argument("--paths_from", default=None, help="run whose own paths the source 'from' uses")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    dev = torch.device(a.device)
    model, args = load(a.run, dev)
    own_lift = model.lift
    other = load(a.paths_from, dev)[0] if a.paths_from else None
    x, m = fixed_set(make_dataset("data", False, 25, 15, random=False, seed=TEST_SEED,
                                  rotation_speed=a.rotation), a.n)
    ctx, tgt = x[:, :15], x[:, 15:25]
    print(f"{a.run} (velocity {args.velocity}, core {getattr(args, 'core', 'conv')}), {a.n} test sequences, "
          f"rotation {a.rotation}", flush=True)
    for src in a.paths:
        t0 = time.time()
        errs, Us = [], []
        for s in range(0, a.n, a.batch):
            c = ctx[s:s + a.batch].to(dev)
            with torch.no_grad():
                if src == "own":
                    model.lift = own_lift
                    pred, aux = model(c, 10)
                    U = aux["U"]
                else:
                    if src == "oracle":
                        U = torch.zeros(len(c), 2, 15, 2, dtype=torch.long, device=dev)
                        U[:, :, 1:] = m[s:s + a.batch, :14].transpose(1, 2).long().to(dev)
                    elif src in ("track", "beam"):
                        U = MotionLift(2, src).to(dev)(c)[2]
                    elif src == "model_beam":
                        model.lift = own_lift
                        U = model_beam(model, c, width=a.beam_width)[0]
                    elif src == "from":
                        U = other(c, 1)[1]["U"]
                    g = Given(2)
                    g.U = U
                    model.lift = g
                    pred, _ = model(c, 10)
                    model.lift = own_lift
            errs.append((pred - tgt[s:s + a.batch].to(dev)).pow(2).mean(dim=(1, 2, 3, 4)).cpu())
            Us.append(U.cpu())
        e, U = torch.cat(errs).numpy(), torch.cat(Us)
        vm = velocity_matches(U, m).float()
        print(f"  {src:10s} mean {e.mean():.2e}  median {np.median(e):.1e}  lost {100 * (e > 1e-2).mean():5.1f}%  "
              f"velocities exact {100 * vm.mean():5.1f}%  pair right at the boundary "
              f"{100 * pair_right(U, m).float().mean():5.1f}%  ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
