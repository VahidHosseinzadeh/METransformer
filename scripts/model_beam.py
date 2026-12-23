"""Beam search over slot paths scored by the network itself (analysis by synthesis).

Like the beam lift, but a hypothesis's energy is the network's own error on the context frames it
has seen: lift the frames 0..t along the hypothesis's paths, run the causal core once, read each
token's output at the next position of the paths, and compare the predictions of frames 1..t with
the frames. Proposals per slot: the peaks of its decoded template (the network's forecast of its
digit) against the next frame, and the frame-pair peaks. A gauge-equivariant network makes this
energy invariant under motions, so the search keeps the gauge law (no ties assumed).
"""
import itertools

import torch

from metransformer.ops import torus_shift
from metransformer.phase_correlation import PhaseCorrelation


@torch.no_grad()
def context_energy(model, x, P):
    """x (N, t+1, C, H, W) frames 0..t, P (N, K, t+1, 2) paths -> mean squared error of the
    network's predictions of frames 1..t (N,), and the slot outputs at time t (N, K, D, h, w)."""
    N, T1 = x.shape[:2]
    K = P.shape[1]
    h, _ = model.transformer(model.tokens(x, P))
    h = h.view(N, K, T1, *h.shape[2:])
    pred = model.read(h[:, :, :-1], P[:, :, 1:])  # predictions of frames 1..t
    return (pred - x[:, 1:]).pow(2).mean(dim=(1, 2, 3, 4)), h[:, :, -1]


@torch.no_grad()
def model_beam(model, x, width=4, n_tmpl=2, n_pair=2, n_boot=3, chunk=512):
    """x (B, T, C, H, W) context -> U (B, K, T, 2), energies (B,)."""
    B, T, C, H, W = x.shape
    K = 2
    dev = x.device
    boot = PhaseCorrelation(n_boot)(x[:, 0], x[:, 1])[0]
    combos0 = list(itertools.combinations_with_replacement(range(n_boot), K))
    paths = torch.zeros(B, len(combos0), K, 2, 2, dtype=torch.long, device=dev)
    paths[:, :, :, 1] = torch.stack([boot[:, list(c)] for c in combos0], dim=1)

    def score(paths, t):
        """paths (B, M, K, t+1, 2) -> energies (B, M), last slot outputs (B, M, K, ...)."""
        M = paths.shape[1]
        xs = x[:, None, :t + 1].expand(B, M, t + 1, C, H, W).reshape(B * M, t + 1, C, H, W)
        ps = paths.reshape(B * M, K, t + 1, 2)
        es, hs = [], []
        for s in range(0, B * M, chunk):
            e, h = context_energy(model, xs[s:s + chunk], ps[s:s + chunk])
            es.append(e)
            hs.append(h)
        return torch.cat(es).view(B, M), torch.cat(hs).view(B, M, K, *hs[0].shape[2:])

    E, hlast = score(paths, 1)
    E, keep = E.topk(min(width, E.shape[1]), dim=1, largest=False)
    ar = torch.arange(B, device=dev)[:, None]
    paths, hlast = paths[ar, keep], hlast[ar, keep]
    pc_t, pc_p = PhaseCorrelation(n_tmpl), PhaseCorrelation(n_pair)
    for t in range(2, T):
        Wb = paths.shape[1]
        prev = paths[:, :, :, -1]
        tmpl = model.state_template(hlast.reshape(B * Wb, K, *hlast.shape[3:])).view(B, Wb, K, 1, H, W)
        ft = x[:, t].mean(dim=1, keepdim=True)[:, None, None].expand(B, Wb, K, 1, H, W)
        c_t = pc_t(torus_shift(tmpl, prev).reshape(-1, 1, H, W), ft.reshape(-1, 1, H, W))[0].view(B, Wb, K, -1, 2)
        c_p = pc_p(x[:, t - 1], x[:, t])[0][:, None, None].expand(B, Wb, K, -1, 2)
        cand = torch.cat([c_t, c_p], dim=3)
        Cn = cand.shape[3]
        combos = torch.tensor(list(itertools.product(range(Cn), repeat=K)), device=dev)  # (J, K)
        J = len(combos)
        new = prev[:, :, None] + torch.stack([cand[:, :, k, combos[:, k]] for k in range(K)], dim=3)  # (B, Wb, J, K, 2)
        child = torch.cat([paths[:, :, None].expand(B, Wb, J, K, t, 2), new[..., None, :]], dim=4)
        # duplicate proposals within a slot make duplicate children: mask all but the first
        same = (cand[:, :, :, :, None] == cand[:, :, :, None, :]).all(-1)
        dup = torch.tril(same, diagonal=-1).any(-1)  # (B, Wb, K, Cn)
        bad = torch.stack([dup[:, :, k, combos[:, k]] for k in range(K)]).any(dim=0)  # (B, Wb, J)
        Ec, hc = score(child.reshape(B, Wb * J, K, t + 1, 2), t)
        Ec = Ec.masked_fill(bad.reshape(B, Wb * J), float("inf"))
        E, idx = Ec.topk(min(width, Wb * J), dim=1, largest=False)
        paths = child.reshape(B, Wb * J, K, t + 1, 2)[ar, idx]
        hlast = hc[ar, idx]
    best = E.argmin(dim=1)
    P = paths[torch.arange(B, device=dev), best]
    U = torch.zeros_like(P)
    U[:, :, 1:] = P[:, :, 1:] - P[:, :, :-1]
    return U, E[torch.arange(B, device=dev), best]
