"""Where does a trained attention head look? For single-period test sets, the attention mass
per lag at the last context step (the step whose output forecasts the first future increment),
per layer, averaged over heads and sequences.

    python -m scripts.attn_lags --heads runs/heads_short/attn_short_s1.pth runs/heads_attn/attn_s1.pth \
        --periods 4 14 --out runs/attn_lags.json

A head that continues a period-p sequence by finding its repeat puts its mass at lag p (or a
multiple); one that recalls trained periods by position has no reason to do so on a held-out p.
Velocities are measured from the frames (scripts/forecast_measured.draw); no labels are read.
"""
import argparse
import json

import torch

from metransformer.dynamics import head_from_state
from moving_mnist.data import TEST_SEED
from scripts.forecast_measured import CTX, draw


@torch.no_grad()
def lag_profile(head, U, max_lag=16):
    """U (N, CTX, 2) measured context velocities -> (layers, max_lag + 1) attention mass per lag
    at the last context step, mean over heads and sequences."""
    for b in head.blocks:
        b["att"].keep = True
    du = head.increments(U.double(), None)[:, 1:]  # steps 1..CTX-1, as forward reads them
    head._run(du)
    out = []
    for b in head.blocks:
        w = b["att"].weights[:, :, -1]  # (N, heads, S): the last step's weights over steps
        S = w.shape[-1]
        lags = torch.arange(S - 1, -1, -1)  # step s has lag S-1-s
        prof = torch.zeros(max_lag + 1, dtype=torch.float64)
        m = w.mean(dim=(0, 1))
        for lag, v in zip(lags.tolist(), m.tolist()):
            prof[min(lag, max_lag)] += v
        out.append(prof)
        b["att"].keep = False
    return torch.stack(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--heads", nargs="+", required=True)
    p.add_argument("--periods", type=int, nargs=2, default=[4, 14])
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--out", default="runs/attn_lags.json")
    a = p.parse_args()
    sets = {q: draw(False, CTX, TEST_SEED + 1000 + q, a.n, period=(q, q))[0]
            for q in range(a.periods[0], a.periods[1] + 1)}
    res = {}
    for path in a.heads:
        head = head_from_state(torch.load(path, map_location="cpu")).double().eval()
        res[path] = {}
        print(path)
        for q, U in sets.items():
            prof = lag_profile(head, U[:, None].reshape(-1, CTX, 2))
            res[path][q] = prof.tolist()
            top = [int(prof[l].argmax()) for l in range(prof.shape[0])]
            print(f"  period {q:2d}: lag with most mass per layer {top}   "
                  f"mass at lag {q} per layer {[round(float(prof[l, min(q, 16)]), 2) for l in range(prof.shape[0])]}",
                  flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
