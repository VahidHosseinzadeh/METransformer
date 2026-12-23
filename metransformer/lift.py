"""Lifts: the moving frames in which the transformer attends.

A lift maps the context X_0..X_{T-1} (B, T, C, H, W) to K integer paths P (B, K, T, 2),
P[:, :, 0] = 0, and to the velocity u (B, K, 2) that continues them past the context,
P_{t+1} = P_t + u. Slot k sees frame t translated by -P^k_t, i.e. in its co-moving frame.
Also returned: the per-step velocities U (B, K, T, 2), U_t = P_t - P_{t-1}, U_0 = 0.

  NoLift      K = 1 and P = 0: a plain, translation-equivariant transformer.
  FlowLift    one slot per velocity v of the lattice V, P^v_t = t v: the flow equivariant
              transformer (Khaliliya & Keller, 2026), which enumerates velocities.
  MotionLift  K slots, P^k_t = sum_{s<=t} u^k_s with u estimated from the frames: the motion
              equivariant transformer, which estimates them.

MotionLift is motion equivariant when its velocity satisfies the gauge law of MELSTM,
u_t[psi X] = u_t[X] + psi_t - psi_{t-1} for translations. Then P_t[psi X] = P_t[X] + psi_t - psi_0,
so the co-moving tokens of psi X are those of X translated by psi_0, whatever the motion.
"""
import itertools

import torch
import torch.nn as nn

from .ops import torus_shift
from .phase_correlation import PhaseCorrelation


class NoLift(nn.Module):
    n_slots = 1

    def forward(self, x, gt_motion=None):
        B, T = x.shape[:2]
        U = torch.zeros(B, 1, T, 2, dtype=torch.long, device=x.device)
        return U, U[:, :, 0], U


class FlowLift(nn.Module):
    def __init__(self, v_range=2):
        super().__init__()
        r = range(-v_range, v_range + 1)
        self.register_buffer("v", torch.tensor(list(itertools.product(r, r)), dtype=torch.long),
                             persistent=False)
        self.n_slots = len(self.v)

    def forward(self, x, gt_motion=None):
        B, T = x.shape[:2]
        t = torch.arange(T, device=x.device)
        P = (t[None, :, None] * self.v[:, None, :]).expand(B, -1, -1, -1)
        u = self.v.expand(B, -1, -1)
        U = u[:, :, None].expand(-1, -1, T, -1).clone()
        U[:, :, 0] = 0
        return P, u, U


class VelocityPicker(nn.Module):
    """A learned peak picker on the displacement torus, for velocity 'learned'.

    For every slot it reads three phase-correlation surfaces over all displacements: its own
    template (placed at P_{t-1}) against X_t, the frame pair PC(X_{t-1}, X_t), and the mean of the
    other slots' template surfaces. Circular convolutions map them to logits over displacements;
    the velocity is the argmax. Under a motion every surface is translated by the same
    gamma_t - gamma_{t-1} (PC shift property), and the convolutions commute with translations,
    so the logits translate too and the argmax obeys the gauge law exactly (unique maxima).
    The logits start as scale * own surface (the last convolution is zero), i.e. as slot-state
    tracking with the slot's template."""

    def __init__(self, hidden=16, layers=3, kernel=5, scale=20.0):
        super().__init__()
        mods, c = [], 3
        for _ in range(layers - 1):
            mods += [nn.Conv2d(c, hidden, kernel, padding=kernel // 2, padding_mode="circular"),
                     nn.GELU()]
            c = hidden
        last = nn.Conv2d(c, 1, kernel, padding=kernel // 2, padding_mode="circular")
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)
        self.net = nn.Sequential(*mods, last)
        self.scale = nn.Parameter(torch.tensor(float(scale)))

    def forward(self, own, pair, other):
        """own, pair, other: (N, H, W) surfaces -> logits (N, H, W), indexed like the surfaces."""
        x = torch.stack([own, pair, other], dim=1)
        return self.scale * own + self.net(x)[:, 0]


class MotionLift(nn.Module):
    """K slots moved by velocities that phase correlation estimates from the frames.

    velocity:
      'track'   slot tracking: t = 1 takes the K strongest peaks of PC(X_0, X_1) (the MELSTM
                bootstrap); from t = pair_steps on, each slot correlates its own template,
                carried to the coordinates of frame t-1, against X_t, and the steps between
                use frame-pair velocities as 'pair' does. The template is parameter-free: the
                slot's co-moving average of the raw frames so far (decay 1) or an exponential
                average, or their pixel-wise minimum ('min'). In the slot's frame its own object
                stands still and accumulates while the others move and blur, so each slot keeps
                to its object and the correspondence between frames never has to be solved.
                A template of only two frames still holds the other objects at half strength,
                which is why the first steps may use frame pairs.
      'pair'    MELSTM's frame-pair velocities: the K strongest peaks of PC(X_{t-1}, X_t),
                assigned to the slots by closeness to their previous velocities.
      'oracle'  the dataset's true velocities (a diagnostic; needs gt_motion and K digits).
      'state'   slot-state tracking, MELSTM's h-tracking: from t = pair_steps on (at least 2),
                the template of slot k is its own transformer output at t-1, rendered by
                state_template, so the paths depend on the network and METransformer.forward
                drives this lift one frame at a time through step(). t = 1 is the bootstrap and
                the steps between use frame pairs, as for 'track'.
      'learned' slot-state tracking with a learned peak picker (VelocityPicker): from
                t = pair_steps on, each slot's template (its own output at t-1, rendered by
                state_template), the frame pair and the other slots' templates give correlation
                surfaces, and circular convolutions turn them into logits over displacements;
                the velocity is their argmax. The logits are returned for a cross-entropy loss
                against the true velocities (train.py --vel_loss_weight), which also reaches the
                template, so that location error trains the tracking and the frame loss the
                rendering. Driven one frame at a time by METransformer.forward, like 'state'.
      'beam'    a beam search over the slot paths of the whole context, scored by how well
                they explain it: a hypothesis (the velocities of all slots up to step t) has
                the energy E_t = mean_{s<=t} |X_s - max_k S_{P^k_s} A^k_t|^2, with A^k_t the
                pixel-wise minimum of the frames s <= t in slot k's frame, i.e. the error of
                the context rebuilt from the slots' min templates along their paths. A wrong
                path erodes its slot's template and leaves frames unexplained. t = 1 takes
                multisets of the beam_boot strongest peaks of PC(X_0, X_1); at t >= 2 each slot
                proposes the beam_tmpl peaks of its template against X_t and the beam_pair peaks
                of PC(X_{t-1}, X_t), every combination over the slots is scored, and the
                beam_width lowest energies survive. The paths use the whole context (not
                causal within it); like the others, the lift has no parameters.
    state_template ('state' only), how a slot output becomes a one-channel template:
      'dec'     the decoder applied to the slot alone (after the read-out norm), as it would
                render the slot's content without the others
      'nmean'   the channel mean after the read-out norm (identically zero at initialisation,
                when the norm's affine is the identity)
      'mean'    the raw channel mean, as MELSTM tracks with h
    """

    def __init__(self, n_slots=2, velocity="track", template="min", decay=1.0, pair_steps=4,
                 state_template="dec", beam_width=8, beam_tmpl=2, beam_pair=2, beam_boot=3,
                 beam_chunk=64):
        super().__init__()
        if velocity not in ("track", "pair", "oracle", "state", "beam", "learned"):
            raise ValueError(f"unknown velocity model {velocity!r}")
        if template not in ("mean", "min"):
            raise ValueError(f"unknown template {template!r}")
        if state_template not in ("dec", "nmean", "mean"):
            raise ValueError(f"unknown state template {state_template!r}")
        self.n_slots = n_slots
        self.velocity = velocity
        self.template = template
        self.decay = decay
        self.pair_steps = pair_steps
        self.state_template = state_template
        self.beam_width, self.beam_chunk = beam_width, beam_chunk
        self.beam_tmpl, self.beam_pair, self.beam_boot = beam_tmpl, beam_pair, beam_boot
        self.pc_boot = PhaseCorrelation(n_modes=n_slots)
        self.pc_track = PhaseCorrelation(n_modes=1)
        self.picker = VelocityPicker() if velocity == "learned" else None
        self.register_buffer("perms", torch.tensor(list(itertools.permutations(range(n_slots)))),
                             persistent=False)
        C = beam_tmpl + beam_pair
        self.register_buffer("beam_combos", torch.tensor(
            list(itertools.product(range(C), repeat=n_slots))).view(-1, n_slots), persistent=False)
        self.register_buffer("boot_combos", torch.tensor(list(
            itertools.combinations_with_replacement(range(beam_boot), n_slots))).view(-1, n_slots),
            persistent=False)

    def forward(self, x, gt_motion=None):
        B, T = x.shape[:2]
        if self.velocity in ("state", "learned"):
            raise RuntimeError(f"velocity {self.velocity!r} needs the slot outputs: "
                               "METransformer.forward drives it through step()")
        if self.velocity == "oracle":
            U = self._oracle(gt_motion, B, T, x.device)
        elif T < 2:
            U = torch.zeros(B, self.n_slots, T, 2, dtype=torch.long, device=x.device)
        elif self.velocity == "pair":
            U = self._pair(x)
        elif self.velocity == "beam":
            U = torch.cat([self._beam(x[s:s + self.beam_chunk])[0]
                           for s in range(0, B, self.beam_chunk)])
        else:
            U = self._track(x)[0]
        return U.cumsum(dim=2), U[:, :, -1], U

    def _oracle(self, gt_motion, B, T, device):
        if gt_motion is None or gt_motion.shape[2] != self.n_slots:
            raise ValueError("velocity 'oracle' needs gt_motion with one digit per slot")
        U = torch.zeros(B, self.n_slots, T, 2, dtype=torch.long, device=device)
        U[:, :, 1:] = gt_motion[:, :T - 1].transpose(1, 2).to(device).long()
        return U

    def _bootstrap(self, x, U):
        U[:, :, 1] = self.pc_boot(x[:, 0], x[:, 1])[0]

    def _pair(self, x):
        B, T = x.shape[:2]
        U = torch.zeros(B, self.n_slots, T, 2, dtype=torch.long, device=x.device)
        self._bootstrap(x, U)
        for t in range(2, T):
            U[:, :, t] = self._pair_step(x, U, t)
        return U

    def state_steps_from(self):
        """The first step whose velocity comes from the slot templates ('state')."""
        return max(2, self.pair_steps)

    def step(self, x, U, t, P, tmpl=None):
        """'state': the velocities of step t >= 1 -> (B, K, 2). The bootstrap at t = 1; frame
        pairs before state_steps_from(); then each slot's template tmpl (B, K, C, H, W, in the
        slot frames, from its output at t-1) placed at P = P_{t-1} and phase-correlated against
        X_t. U (B, K, T, 2) holds the velocities of the steps before t."""
        if t == 1:
            return self.pc_boot(x[:, 0], x[:, 1])[0]
        if t < self.state_steps_from():
            return self._pair_step(x, U, t)
        B, K = tmpl.shape[:2]
        H, W = x.shape[-2:]
        placed = torus_shift(tmpl.mean(dim=2, keepdim=True), P).reshape(B * K, 1, H, W)
        frame = x[:, t].mean(dim=1, keepdim=True)[:, None].expand(B, K, 1, H, W)
        return self.pc_track(placed, frame.reshape(B * K, 1, H, W))[0].view(B, K, 2)

    @property
    def tracks_with_state(self):
        """Velocities that need the network's slot outputs (the context runs frame by frame)."""
        return self.velocity in ("state", "learned")

    def learned_logits(self, x, t, P, tmpl):
        """'learned', step t >= state_steps_from(): logits (B, K, H*W) over the displacement
        surface (index p <-> velocity -p, as PhaseCorrelation.index_to_velocity). tmpl
        (B, K, C, H, W) in the slot frames, placed at P = P_{t-1}; gradients reach it."""
        B, K = tmpl.shape[:2]
        H, W = x.shape[-2:]
        placed = torus_shift(tmpl.mean(dim=2, keepdim=True), P).reshape(B * K, 1, H, W)
        frame = x[:, t].mean(dim=1, keepdim=True)
        own = self.pc_track.surface(placed, frame[:, None].expand(B, K, 1, H, W).reshape(B * K, 1, H, W))
        own = own.view(B, K, H, W)
        with torch.no_grad():
            pair = self.pc_track.surface(x[:, t - 1], x[:, t])[:, None].expand(B, K, H, W)
        other = (own.sum(dim=1, keepdim=True) - own) / max(1, K - 1)
        logits = self.picker(own.reshape(B * K, H, W), pair.reshape(B * K, H, W),
                             other.reshape(B * K, H, W))
        return logits.view(B, K, H * W)

    @staticmethod
    def logits_to_velocity(logits, H, W):
        """argmax of (..., H*W) logits -> velocities (..., 2), int64 (dx, dy)."""
        return PhaseCorrelation.index_to_velocity(logits.argmax(dim=-1), H, W)

    @staticmethod
    def velocity_to_index(v, H, W):
        """Inverse of index_to_velocity: velocities (..., 2) -> flat surface indices."""
        return ((-v[..., 1]) % H) * W + ((-v[..., 0]) % W)

    def _pair_step(self, x, U, t):
        """The K peaks of PC(X_{t-1}, X_t), each slot given the one closest to its U_{t-1}."""
        cand = self.pc_boot(x[:, t - 1], x[:, t])[0]
        cost = (cand[:, self.perms] - U[:, None, :, t - 1]).pow(2).sum(dim=(2, 3))
        best = self.perms[cost.argmin(dim=1)]
        return torch.gather(cand, 1, best[..., None].expand(*best.shape, 2))

    def _track(self, x):
        """-> U (B, K, T, 2) and the final templates (B, K, 1, H, W) in the slot frames."""
        B, T, C, H, W = x.shape
        K = self.n_slots
        f = x.mean(dim=2, keepdim=True)
        frame = lambda t: f[:, t, None].expand(B, K, 1, H, W)
        U = torch.zeros(B, K, T, 2, dtype=torch.long, device=x.device)
        self._bootstrap(x, U)
        P = U[:, :, 1]
        acc, weight = self._accumulate(None, 0.0, frame(0))
        acc, weight = self._accumulate(acc, weight, torus_shift(frame(1), -P))
        for t in range(2, T):
            if t < self.pair_steps:
                U[:, :, t] = self._pair_step(x, U, t)
            else:
                tmpl = torus_shift(acc / weight, P).reshape(B * K, 1, H, W)
                U[:, :, t] = self.pc_track(tmpl, frame(t).reshape(B * K, 1, H, W))[0].view(B, K, 2)
            P = P + U[:, :, t]
            acc, weight = self._accumulate(acc, weight, torus_shift(frame(t), -P))
        return U, acc / weight

    @torch.no_grad()
    def _beam(self, x):
        """-> U (B, K, T, 2) and the energy of the chosen paths (B,). Hypotheses are kept as
        positions P (B, W, K, t+1, 2) and min templates A (B, W, K, 1, H, W)."""
        f = x.mean(dim=2, keepdim=True)
        B, T = f.shape[:2]
        H, W = f.shape[-2:]
        K = self.n_slots
        ar = torch.arange(B, device=f.device)[:, None]

        def placed_along(paths, A):
            """Templates (..., 1, H, W) moved to every position of their paths (..., n, 2)."""
            n = paths.shape[-2]
            return torus_shift(A.unsqueeze(-4).expand(*A.shape[:-3], n, *A.shape[-3:]), paths)

        def keep_best(E, n):
            n = min(n, E.shape[1])
            return E.topk(n, dim=1, largest=False)

        boot = PhaseCorrelation(self.beam_boot)(f[:, 0], f[:, 1])[0]
        paths = torch.zeros(B, len(self.boot_combos), K, 2, 2, dtype=torch.long, device=f.device)
        paths[:, :, :, 1] = boot[:, self.boot_combos]
        A = torch.minimum(f[:, 0, None, None], torus_shift(
            f[:, 1, None, None].expand(B, *paths.shape[1:3], 1, H, W), -paths[:, :, :, 1]))
        rec = placed_along(paths, A).max(dim=2).values
        E, keep = keep_best((rec - f[:, None, :2]).pow(2).mean(dim=(2, 3, 4, 5)), self.beam_width)
        paths, A = paths[ar, keep], A[ar, keep]

        pc_tmpl, pc_pair = PhaseCorrelation(self.beam_tmpl), PhaseCorrelation(self.beam_pair)
        combos = self.beam_combos
        for t in range(2, T):
            Wb = paths.shape[1]
            prev = paths[:, :, :, -1]
            ft = f[:, t, None, None].expand(B, Wb, K, 1, H, W)
            c_tmpl = pc_tmpl(torus_shift(A, prev).reshape(-1, 1, H, W),
                             ft.reshape(-1, 1, H, W))[0].view(B, Wb, K, -1, 2)
            c_pair = pc_pair(f[:, t - 1], f[:, t])[0][:, None, None].expand(B, Wb, K, -1, 2)
            cand = torch.cat([c_tmpl, c_pair], dim=3)  # (B, Wb, K, C, 2)
            C = cand.shape[3]
            same = (cand[:, :, :, :, None] == cand[:, :, :, None, :]).all(-1)
            dup = torch.tril(same, diagonal=-1).any(-1)  # repeats an earlier candidate
            new = prev[:, :, :, None] + cand
            cpaths = torch.cat([paths[:, :, :, None].expand(B, Wb, K, C, t, 2), new[..., None, :]],
                               dim=4)
            cA = torch.minimum(A[:, :, :, None], torus_shift(ft[:, :, :, None].expand(
                B, Wb, K, C, 1, H, W), -new))
            cplaced = placed_along(cpaths, cA)  # (B, Wb, K, C, t+1, 1, H, W)
            # every combination of one candidate per slot, by broadcasting: slot k varies along
            # axis 2 + k, so the flattened axes enumerate itertools.product, i.e. combos
            rec, bad = None, None
            for k in range(K):
                shape = [B, Wb] + [1] * K
                shape[2 + k] = C
                r = cplaced[:, :, k].reshape(*shape, *cplaced.shape[4:])
                d = dup[:, :, k].reshape(shape)
                rec = r if rec is None else torch.maximum(rec, r)
                bad = d if bad is None else bad | d
            rec = rec.reshape(B, Wb, -1, *cplaced.shape[4:])
            Ec = (rec - f[:, None, None, :t + 1]).pow(2).mean(dim=(3, 4, 5, 6))  # (B, Wb, J)
            Ec = Ec.masked_fill(bad.reshape(B, Wb, -1), float("inf"))
            E, idx = keep_best(Ec.reshape(B, -1), self.beam_width)
            hyp, j = idx // len(combos), idx % len(combos)
            pick = combos[j]  # (B, n, K)
            slots = torch.arange(K, device=f.device)
            paths = cpaths[ar[..., None], hyp[..., None], slots, pick]
            A = cA[ar[..., None], hyp[..., None], slots, pick]
        best = E.argmin(dim=1)
        P = paths[ar[:, 0], best]
        U = torch.zeros_like(P)
        U[:, :, 1:] = P[:, :, 1:] - P[:, :, :-1]
        return U, E[ar[:, 0], best]

    def _accumulate(self, acc, weight, canon):
        if acc is None:
            return canon, 1.0
        if self.template == "min":
            return torch.minimum(acc, canon), 1.0
        return self.decay * acc + canon, self.decay * weight + 1.0


def comoving_template(x, P, kind="mean"):
    """The pixel-wise mean or minimum over time of the frames in each slot's co-moving frame.

    x: (B, T, C, H, W), P: (B, K, T, 2) -> (B, K, C, H, W)."""
    B, T = x.shape[:2]
    K = P.shape[1]
    canon = torus_shift(x[:, None].expand(B, K, *x.shape[1:]), -P)
    return canon.mean(dim=2) if kind == "mean" else canon.amin(dim=2)


def make_lift(name, n_slots=2, v_range=2, velocity="track", template="min", decay=1.0,
              pair_steps=4, state_template="dec", beam_width=8):
    if name == "none":
        return NoLift()
    if name == "flow":
        return FlowLift(v_range)
    if name == "motion":
        return MotionLift(n_slots, velocity, template, decay, pair_steps, state_template,
                          beam_width=beam_width)
    raise ValueError(f"unknown lift {name!r}")
