"""The motion equivariant transformer for next-frame prediction.

Every frame is embedded by a circular convolution and lifted into the K slot frames
(lift.py): slot k sees frame t translated by -P^k_t. A causal transformer, whose projections
are convolutions and whose norm acts per pixel, runs along time in each slot, with weights
shared across slots. A pixel of a slot frame at time t therefore attends to the same object
point at earlier times: in image coordinates, the query of frame t at x reads the keys and
values of frame s at x - (P_t - P_s), i.e. transported by T_{t,s} (MELSTM, Sec. 6). To predict
frame t+1, each slot's output is moved to P^k_{t+1}, the slots are max-pooled and a
convolutional decoder renders the frame. Past the context the paths continue at the last
velocity, and the predictions are fed back as the next tokens. With the lift's 'state'
velocity, each slot tracks with its own output (MELSTM's h-tracking), so the context too runs
one frame at a time.

With every operation translation-equivariant, and the slot tokens of psi X equal to those of X
up to the global offset psi_0 (lift.py), the predictions transform with the motion psi
(continued at its last velocity past the context).

With a velocity head (dynamics.py) the rollout follows the head's forecasts of each slot's path
instead of the last velocity. Training then splits location from shape: the lift measures the
paths on the true future frames, the rollout is rendered along them (the frame loss trains the
network, the shape), and the head's forecasts are scored against the measured velocities (the
location loss trains the head). The two losses reach disjoint parameters.
"""
import torch
import torch.utils.checkpoint
import torch.nn as nn

from .dynamics import integer_steps, torus_wrap
from .ops import ChannelNorm, circular_conv, torus_shift


class TemporalAttention(nn.Module):
    """Causal multi-head self-attention along time within one slot frame.

    mode 'pixel': every pixel attends to its own past, one softmax per pixel. mode 'frame':
    one weight per pair of frames from the inner product of the whole maps (as in the FET).
    The logits get a learned bias per head and time lag, b[min(t - s, max_dist - 1)];
    window, if set, hides frames more than window - 1 steps back.
    """

    def __init__(self, dim, heads, mode="pixel", max_dist=16, window=None):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        if mode not in ("pixel", "frame"):
            raise ValueError(f"unknown attention mode {mode!r}")
        self.heads, self.mode, self.max_dist, self.window = heads, mode, max_dist, window
        self.qkv = circular_conv(dim, 3 * dim, 1)
        self.proj = circular_conv(dim, dim, 1)
        self.time_bias = nn.Parameter(torch.zeros(heads, max_dist))

    def forward(self, x, cache=None, t0=0):
        """x: (N, T, C, H, W), the frames t0..t0+T-1; cache: keys and values of frames < t0.
        -> (N, T, C, H, W) and the cache extended by these frames.

        The cache is a list of (keys, values) chunks, one per call. With gradients on they
        are not concatenated: a concatenation per rollout step would keep a copy of the
        whole past for the backward pass. Without gradients they are merged into one.

        Queries, keys and values are laid out (N, heads, head_dim, time, pixel). Pixel
        attention takes its dot products as broadcast products summed over head_dim, along
        contiguous pixel rows: as a batched matmul it would be one tiny (T x head_dim) GEMM
        per pixel, which ran at ~1% of an A100's throughput."""
        N, T, C, H, W = x.shape
        h, d = self.heads, C // self.heads
        qkv = self.qkv(x.reshape(N * T, C, H, W)).view(N, T, 3, h, d, H * W)
        q, k, v = qkv.permute(2, 0, 3, 4, 1, 5).unbind(0)
        cache = list(cache or []) + [(k, v)]
        if not torch.is_grad_enabled() and len(cache) > 1:
            cache = [tuple(torch.cat(c, dim=3) for c in zip(*cache))]
        sizes = [k.shape[3] for k, _ in cache]
        lag = (torch.arange(t0, t0 + T, device=x.device)[:, None]
               - torch.arange(sum(sizes), device=x.device)[None, :])
        hidden = lag < 0
        if self.window:
            hidden = hidden | (lag >= self.window)
        bias = self.time_bias[:, lag.clamp(0, self.max_dist - 1)].masked_fill(hidden, float("-inf"))
        if self.mode == "pixel":
            logits = torch.cat([(q.unsqueeze(4) * k.unsqueeze(3)).sum(dim=2) for k, _ in cache],
                               dim=3)
            att = (logits * d ** -0.5 + bias[..., None]).softmax(dim=3).split(sizes, dim=3)
            out = sum((a.unsqueeze(2) * v.unsqueeze(3)).sum(dim=4) for a, (_, v) in zip(att, cache))
        else:
            logits = torch.cat([torch.einsum("nhdtp,nhdsp->nhts", q, k) for k, _ in cache], dim=-1)
            att = (logits * (d * H * W) ** -0.5 + bias).softmax(dim=-1).split(sizes, dim=-1)
            out = sum(torch.einsum("nhts,nhdsp->nhdtp", a, v) for a, (_, v) in zip(att, cache))
        out = out.permute(0, 3, 1, 2, 4).reshape(N * T, C, H, W)
        return self.proj(out).view(N, T, C, H, W), cache


class Block(nn.Module):
    """Pre-norm transformer block; the MLP's first convolution mixes space."""

    def __init__(self, dim, heads, mlp_hidden, kernel=3, **attn_kw):
        super().__init__()
        self.norm1 = ChannelNorm(dim)
        self.attn = TemporalAttention(dim, heads, **attn_kw)
        self.norm2 = ChannelNorm(dim)
        self.mlp = nn.Sequential(circular_conv(dim, mlp_hidden, kernel), nn.GELU(),
                                 circular_conv(mlp_hidden, dim, 1))

    def forward(self, x, cache=None, t0=0):
        a, cache = self.attn(self.norm1(x), cache, t0)
        x = x + a
        N, T, C, H, W = x.shape
        x = x + self.mlp(self.norm2(x).reshape(N * T, C, H, W)).view(N, T, C, H, W)
        return x, cache


class METransformer(nn.Module):
    """Next-frame predictor: lift, causal transformer per slot, slot pooling, decoder.

    The lift decides the model: NoLift gives a plain transformer, FlowLift the flow
    equivariant transformer, MotionLift the motion equivariant one. All share these weights.
    """

    def __init__(self, lift, in_channels=1, dim=32, depth=2, heads=4, mlp_hidden=48, kernel=3,
                 attn="pixel", max_dist=16, window=None, slot_reduce="max", decoder_hidden=32,
                 detach_feedback=False, checkpoint=False, dynamics=None, transport=None):
        super().__init__()
        if slot_reduce not in ("max", "mean", "sum"):
            raise ValueError(f"unknown slot_reduce {slot_reduce!r}")
        self.lift = lift
        self.dynamics = dynamics
        # None: the exact integer torus shift; a module (e.g. transport.LearnedTransport) moves
        # the tokens into the slot frames and the slot outputs back instead. The lift still
        # measures the paths with its own shifts.
        self.transport = transport
        self.slot_reduce = slot_reduce
        self.detach_feedback = detach_feedback
        self.checkpoint = checkpoint
        self.embed = circular_conv(in_channels, dim, kernel)
        self.blocks = nn.ModuleList(
            Block(dim, heads, mlp_hidden, kernel, mode=attn, max_dist=max_dist, window=window)
            for _ in range(depth))
        self.norm = ChannelNorm(dim)
        self.decoder = nn.Sequential(circular_conv(dim, decoder_hidden, 3), nn.GELU(),
                                     circular_conv(decoder_hidden, in_channels, 3))

    def tokens(self, frames, P):
        """frames (B, T, C, H, W), P (B, K, T, 2) -> slot tokens (B*K, T, D, H, W)."""
        B, T, C, H, W = frames.shape
        K = P.shape[1]
        z = self.embed(frames.reshape(B * T, C, H, W)).view(B, 1, T, -1, H, W)
        if self.transport is not None:  # broadcasts over the slots: one FFT per frame
            return self.transport(z, -P).reshape(B * K, T, -1, H, W)
        return torus_shift(z.expand(B, K, T, -1, H, W), -P).reshape(B * K, T, -1, H, W)

    def transformer(self, tokens, caches=None, t0=0):
        """With checkpoint on (and gradients), each block keeps only its input and outputs
        and recomputes the rest in the backward pass."""
        caches = caches or [None] * len(self.blocks)
        new = []
        for block, cache in zip(self.blocks, caches):
            if self.checkpoint and torch.is_grad_enabled():
                tokens, cache = torch.utils.checkpoint.checkpoint(block, tokens, cache, t0,
                                                                  use_reentrant=False)
            else:
                tokens, cache = block(tokens, cache, t0)
            new.append(cache)
        return tokens, new

    def state_template(self, y):
        """Slot outputs y (B, K, D, H, W) -> one-channel templates (B, K, 1, H, W) in the slot
        frames, as the lift's state_template says ('state' velocity)."""
        kind = self.lift.state_template
        if kind == "dec":
            B, K = y.shape[:2]
            z = self.slot_features(y)
            out = self.decoder(z.reshape(B * K, *z.shape[2:]))
            return out.view(B, K, *out.shape[1:]).mean(dim=2, keepdim=True)
        if kind == "nmean":
            return self.slot_features(y).mean(dim=2, keepdim=True)
        return y.mean(dim=2, keepdim=True)

    def _state_context(self, x):
        """The context pass with slot-state tracking: the velocity of slot k at step t comes
        from its own output at t-1 (its prediction of frame t), so the paths depend on the
        transformer and the context runs one frame at a time with the key/value cache. The
        velocities are argmaxes, constants for the gradient, like every lift's.
        -> h (B, K, T, D, H, W), P (B, K, T, 2), U (B, K, T, 2), caches."""
        lift = self.lift
        B, T = x.shape[:2]
        H, W = x.shape[-2:]
        K = lift.n_slots
        U = torch.zeros(B, K, T, 2, dtype=torch.long, device=x.device)
        P = torch.zeros(B, K, 2, dtype=torch.long, device=x.device)
        hs, paths, caches, y, logits = [], [], None, None, []
        learned = lift.velocity == "learned"
        for t in range(T):
            if t >= 1:
                if learned and t >= lift.state_steps_from():
                    # the template keeps its gradient, so the velocity loss reaches the network,
                    # unless the lift detaches it (the loss split: location error trains the
                    # picker only, the frame loss the network)
                    if getattr(lift, "detach_template", False):
                        with torch.no_grad():  # also keeps the norm and decoder out of it
                            tmpl = self.state_template(y)
                    else:
                        tmpl = self.state_template(y)
                    lg = lift.learned_logits(x, t, P, tmpl)
                    U[:, :, t] = lift.logits_to_velocity(lg.detach(), H, W)
                    logits.append(lg)
                else:
                    with torch.no_grad():
                        tmpl = (self.state_template(y.detach())
                                if t >= lift.state_steps_from() else None)
                        U[:, :, t] = lift.step(x, U, t, P, tmpl)
            P = P + U[:, :, t]
            paths.append(P)
            h, caches = self.transformer(self.tokens(x[:, t:t + 1], P[:, :, None]), caches, t)
            y = h.view(B, K, *h.shape[2:])
            hs.append(y)
        self._vel_logits = torch.stack(logits, dim=2) if logits else None  # (B, K, steps, H*W)
        return torch.stack(hs, dim=2), torch.stack(paths, dim=2), U, caches

    def slot_features(self, y):
        """Slot outputs (..., D, H, W) -> the normalized pixel features the read-out moves and
        pools (..., D, H, W): the final norm N_f."""
        return self.norm(y)

    def read(self, y, P):
        """Slot outputs y (B, K, ..., D, H, W) in the slot frames, placed at P (B, K, ..., 2)
        -> frames (B, ..., C, H, W)."""
        y = self.slot_features(y)
        y = torus_shift(y, P) if self.transport is None else self.transport(y, P)
        if self.slot_reduce == "max":
            y = y.max(dim=1).values
        else:
            y = y.mean(dim=1) if self.slot_reduce == "mean" else y.sum(dim=1)
        out = self.decoder(y.reshape(-1, *y.shape[-3:]))
        return out.view(*y.shape[:-3], *out.shape[-3:])

    def forward(self, context, pred_len, gt_motion=None, context_predictions=False,
                return_slots=False, future=None, rollout=None):
        """context (B, T, C, H, W) -> predictions of frames T..T+pred_len-1 and an aux dict.

        aux: P, U from the lift; with context_predictions, also 'context_pred', the predictions
        of frames 1..T-1 read at the lifted paths (the velocity measured on the target frame);
        with return_slots, also 'slot_h', the last block's output of every slot at times
        0..T+pred_len-2 (time t predicts frame t+1), and 'paths', the slot offsets at times
        0..T+pred_len-1.

        future (B, >= pred_len, C, H, W), the true next frames, makes the lift measure the
        paths on context and future together (training, or the measured-path ceiling); it needs
        a lift that runs without the network (track, pair, beam). rollout chooses the velocities
        past the context: 'frozen' (the last one), 'dynamics' (the head's forecasts) or
        'measured' (those measured on future); by default 'measured' when future is given, else
        'dynamics' with a head, else 'frozen'. With a head, aux also holds 'vel_ctx_forecast'
        (B, K, T-2, 2), the one-step forecasts of U[:, :, 2:], and 'vel_forecast'
        (B, K, pred_len, 2), the open-loop forecasts past the context (both continuous), and with
        future 'vel_measured' (B, K, T+pred_len, 2), the measured velocities they are scored on.
        """
        B, T = context.shape[:2]
        measured = None
        if future is not None:
            if getattr(self.lift, "velocity", None) not in ("track", "pair", "beam"):
                raise ValueError("measuring the future needs a lift without the network "
                                 "(velocity track, pair or beam)")
            with torch.no_grad():
                U_full = self.lift(torch.cat([context, future[:, :pred_len]], dim=1))[2]
            U, measured = U_full[:, :, :T], U_full[:, :, T:]
            P, u = U.cumsum(dim=2), U[:, :, -1]
            h, caches = self.transformer(self.tokens(context, P))
            h = h.view(B, P.shape[1], T, *h.shape[2:])
        elif getattr(self.lift, "tracks_with_state", False):
            h, P, U, caches = self._state_context(context)
            u = U[:, :, -1]
        else:
            P, u, U = self.lift(context, gt_motion)
            h, caches = self.transformer(self.tokens(context, P))
            h = h.view(B, P.shape[1], T, *h.shape[2:])
        K = P.shape[1]
        aux = {"P": P, "U": U}
        mode = rollout or ("measured" if measured is not None
                           else "dynamics" if self.dynamics is not None else "frozen")
        if self.dynamics is not None:
            aux["vel_ctx_forecast"], aux["vel_forecast"] = self.dynamics(
                U, pred_len, torus=(context.shape[-1], context.shape[-2]))
            if measured is not None:
                aux["vel_measured"] = U_full
        if mode == "frozen":
            steps = u[:, :, None].expand(B, K, pred_len, 2)
        elif mode == "dynamics":
            if self.dynamics is None:
                raise ValueError("rollout 'dynamics' needs a velocity head")
            steps = integer_steps(aux["vel_forecast"].detach())
        elif mode == "measured":
            if measured is None:
                raise ValueError("rollout 'measured' needs the future frames")
            steps = measured
        else:
            raise ValueError(f"unknown rollout {mode!r}")
        if getattr(self.lift, "velocity", None) == "learned":
            aux["vel_logits"] = self._vel_logits  # steps state_steps_from() .. T-1
            self._vel_logits = None
        if context_predictions:
            aux["context_pred"] = self.read(h[:, :, :-1], P[:, :, 1:])
        slot_h, paths = ([h], [P]) if return_slots else (None, None)

        y, Pt, preds = h[:, :, -1], P[:, :, -1], []
        for j in range(pred_len):
            Pt = Pt + steps[:, :, j]
            frame = self.read(y, Pt)
            preds.append(frame)
            if return_slots:
                paths.append(Pt[:, :, None])
            if j + 1 == pred_len:
                break
            fed = frame.detach() if self.detach_feedback else frame
            h, caches = self.transformer(self.tokens(fed[:, None], Pt[:, :, None]), caches, T + j)
            y = h.view(B, K, *h.shape[2:])
            if return_slots:
                slot_h.append(y[:, :, None])
        if return_slots:
            aux["slot_h"] = torch.cat(slot_h, dim=2)
            aux["paths"] = torch.cat(paths, dim=2)
        return torch.stack(preds, dim=1), aux
