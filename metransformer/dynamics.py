"""A velocity forecaster for the slot paths: the process model of a predict-then-measure filter.

Ported from FEConvLSTM branch u-rnn-model (moving_mnist/velocity_dynamics_model.py, arch 'gru').
A GRU per slot (weights shared over the slots) reads the slot's measured velocity increments
du_t = u_t - u_{t-1} and outputs the next increment, u_{t+1} = u_t + Delta_t. While frames arrive
the velocities come from the measurement (phase correlation, the beam); past the context the head
runs open loop on its own forecasts. The output layer starts at zero, so an untrained head is
exactly the frozen rollout (the continuation MET's theorem assumes).

inputs 'du': the head sees increments only, so adding a constant v to every velocity (a camera pan
at constant speed) adds exactly v to every forecast, and MET with the head stays equivariant to
constant pans. inputs 'du_u': it also sees the velocity itself, which helps where the absolute
speed reveals the phase of the motion, at the cost of that guarantee. The state lives in
velocity-increment space and is never transported.

Velocities are displacements on the torus: phase correlation reports them modulo the frame size,
so a pan can wrap a measured velocity around (8 + 3 = -9 on a 20 px torus). Given the frame size,
the head reads its increments modulo it, and a pan then adds the same torus element to every
forecast, wrapped measurements included.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


def torus_wrap(d, torus):
    """Displacements d (..., 2) as (dx, dy) -> the representatives in [-W/2, W/2) x [-H/2, H/2)
    for torus = (W, H); torus None leaves d as it is."""
    if torus is None:
        return d
    n = d.new_tensor(torus)
    return torch.remainder(d + n / 2, n) - n / 2


class VelocityDynamicsHead(nn.Module):
    def __init__(self, state_dim=32, inputs="du"):
        super().__init__()
        if inputs not in ("du", "du_u"):
            raise ValueError(f"unknown head inputs {inputs!r}")
        self.inputs, self.state_dim = inputs, state_dim
        self.gru = nn.GRUCell(2 if inputs == "du" else 4, state_dim)
        self.out = nn.Linear(state_dim, 2)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def _step(self, u, du, s):
        x = du if self.inputs == "du" else torch.cat([du, u], dim=-1)
        s = self.gru(x, s)
        return u + self.out(s), s

    def forward(self, U, n_future, torus=None):
        """U (B, K, T, 2): the measured velocities of the context, U[:, :, t] the displacement
        from frame t-1 to t (U[:, :, 0] = 0, T >= 2); torus (W, H), the frame size, wraps the
        increments the head reads (None: no wrapping) -> (ctx, fut):

          ctx (B, K, T-2, 2) the one-step forecasts of U[:, :, 2:T], each made from the measured
                             velocities before it (teacher forced)
          fut (B, K, n_future, 2) the forecasts of the next n_future velocities, open loop: each
                             step reads its own previous forecast

        Both continuous. The increment is held at 0 until two velocities exist (u_1 - u_0 would
        read as an acceleration from rest)."""
        B, K, T, _ = U.shape
        if T < 2:
            raise ValueError("the head needs at least two context frames")
        U = U.to(self.out.weight.dtype).reshape(B * K, T, 2)
        s = U.new_zeros(B * K, self.state_dim)
        steps = []
        for t in range(1, T):
            du = torus_wrap(U[:, t] - U[:, t - 1], torus) if t >= 2 else torch.zeros_like(U[:, t])
            u_next, s = self._step(U[:, t], du, s)
            steps.append(u_next)
        fut, prev = [steps[-1]], U[:, T - 1]
        for _ in range(1, n_future):
            u = fut[-1]
            u_next, s = self._step(u, torus_wrap(u - prev, torus), s)
            prev = u
            fut.append(u_next)
        ctx = (torch.stack(steps[:-1], dim=1).view(B, K, T - 2, 2) if T > 2
               else U.new_zeros(B, K, 0, 2))
        return ctx, torch.stack(fut, dim=1).view(B, K, n_future, 2)


def integer_steps(fut):
    """Continuous forecasts (..., n, 2) -> integer per-step displacements (..., n, 2), int64,
    whose running sums are the rounded running sums of the forecasts: positions are rounded,
    not velocities, so rounding errors do not accumulate along the rollout. Halves round up
    (floor(x + 1/2)), so adding an integer to every forecast adds it to every step exactly."""
    cum = (fut.cumsum(dim=-2) + 0.5).floor()
    return torch.diff(cum, dim=-2, prepend=torch.zeros_like(cum[..., :1, :])).long()


class OscillatorHead(nn.Module):
    """An LTA-style velocity forecaster: identification learned, generation an exact group action.

    A GRU encoder (as in VelocityDynamicsHead) reads the slot's velocity increments; from its
    state after step t it gives a latent s_t (2 * blocks) and a group element G_t = exp(sum_k
    z_k Omega_k), Omega_k skew-symmetric and block diagonal with 2x2 blocks, i.e. a rotation by
    an angle theta_{t,b} per block (the commuting special case of LTA's transforms). The velocity
    j steps after t is forecast as

        u_{t+j} = u_t + C (G_t^j - I) s_t,      G_t^j = exp(j sum_k z_k Omega_k),

    so the rollout past the context is G applied j times (it composes exactly) and needs no
    feedback of forecasts. Harmonic motion is this form exactly (a drift plus rotating phasors);
    piecewise-constant motion is s = 0. C starts at zero: an untrained head is the frozen rollout.
    Increments only, so constant pans add to every forecast exactly, as for VelocityDynamicsHead.
    """

    def __init__(self, state_dim=32, blocks=4):
        super().__init__()
        self.state_dim, self.blocks = state_dim, blocks
        self.gru = nn.GRUCell(2, state_dim)
        self.theta = nn.Linear(state_dim, blocks)
        self.s = nn.Linear(state_dim, 2 * blocks)
        self.C = nn.Linear(2 * blocks, 2, bias=False)
        nn.init.zeros_(self.C.weight)

    def _forecast(self, u, h, j):
        """u (N, 2), encoder states h (N, S), steps j (n,) -> forecasts (N, n, 2)."""
        theta = self.theta(h)[:, None] * j[None, :, None].to(h.dtype)  # (N, n, blocks)
        s = self.s(h).view(-1, 1, self.blocks, 2)
        c, si = theta.cos(), theta.sin()
        rot = torch.stack([c * s[..., 0] - si * s[..., 1], si * s[..., 0] + c * s[..., 1]], -1)
        return u[:, None] + self.C((rot - s).flatten(2))

    def forward(self, U, n_future, torus=None):
        """As VelocityDynamicsHead.forward: -> ctx (B, K, T-2, 2), the one-step forecasts of
        U[:, :, 2:T], and fut (B, K, n_future, 2), the forecasts of the next n_future velocities
        from the state after the last context step."""
        B, K, T, _ = U.shape
        if T < 2:
            raise ValueError("the head needs at least two context frames")
        U = U.to(self.C.weight.dtype).reshape(B * K, T, 2)
        h = U.new_zeros(B * K, self.state_dim)
        one = torch.ones(1, device=U.device)
        ctx = []
        for t in range(1, T):
            du = torus_wrap(U[:, t] - U[:, t - 1], torus) if t >= 2 else torch.zeros_like(U[:, t])
            h = self.gru(du, h)
            if t < T - 1:
                ctx.append(self._forecast(U[:, t], h, one)[:, 0])
        fut = self._forecast(U[:, T - 1], h, torch.arange(1, n_future + 1, device=U.device))
        ctx = torch.stack(ctx, dim=1).view(B, K, T - 2, 2) if ctx else U.new_zeros(B, K, 0, 2)
        return ctx, fut.view(B, K, n_future, 2)


class TokenHead(nn.Module):
    """Velocity increments as tokens: a GRU reads the slot's measured increments du_t (one-hot
    per axis, clamped to +-max_du) and gives logits over the next increment per axis.

    Forecasts take the argmax, the mode: frame MSE rewards only the exact position, and where
    several continuations fit the context a regression to the conditional mean rounds to none of
    them. Training is teacher forced: every step's logits are scored by cross-entropy against the
    increment measured next (loss, over context and future); past the context the head feeds back
    its own argmax (greedy decoding). Increments only, so constant pans add to every forecast
    exactly. The output starts as the frozen rollout (zero weights, the bias on du = 0).
    """

    def __init__(self, state_dim=32, max_du=8):
        super().__init__()
        self.state_dim, self.max_du = state_dim, max_du
        n = 2 * max_du + 1
        self.gru = nn.GRUCell(2 * n, state_dim)
        self.out = nn.Linear(state_dim, 2 * n)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias.view(2, n)[:, max_du] = 1.0

    def _onehot(self, du):
        n = 2 * self.max_du + 1
        idx = du.round().long().clamp(-self.max_du, self.max_du) + self.max_du
        return F.one_hot(idx, n).flatten(-2).to(self.out.weight.dtype)

    def _logits(self, h):
        return self.out(h).view(-1, 2, 2 * self.max_du + 1)

    def increments(self, U, torus=None):
        """U (N, T, 2) -> du (N, T, 2) with du[:, 0] = du[:, 1] = 0 (no increment before two
        velocities), wrapped on the torus."""
        du = torus_wrap(U[:, 1:] - U[:, :-1], torus)
        du = torch.cat([torch.zeros_like(U[:, :2]), du[:, 1:]], dim=1)
        return du

    def loss(self, U, torus=None):
        """Teacher-forced cross-entropy of the next increment at every step 1..T-2 of measured
        velocities U (B, K, T, 2) (context and future together)."""
        B, K, T, _ = U.shape
        U = U.to(self.out.weight.dtype).reshape(B * K, T, 2)
        du = self.increments(U, torus)
        h = U.new_zeros(B * K, self.state_dim)
        logits = []
        for t in range(1, T - 1):
            h = self.gru(self._onehot(du[:, t]), h)
            logits.append(self._logits(h))
        logits = torch.stack(logits, dim=1)  # (N, T-2, 2, n): step t predicts du[:, t + 1]
        target = du[:, 2:].round().long().clamp(-self.max_du, self.max_du) + self.max_du
        return F.cross_entropy(logits.flatten(0, 2), target.flatten())

    def forward(self, U, n_future, torus=None):
        """As VelocityDynamicsHead.forward, with integer-valued forecasts: ctx (B, K, T-2, 2) the
        one-step argmax forecasts of U[:, :, 2:T], fut (B, K, n_future, 2) greedy decoding."""
        B, K, T, _ = U.shape
        if T < 2:
            raise ValueError("the head needs at least two context frames")
        U = U.to(self.out.weight.dtype).reshape(B * K, T, 2)
        du = self.increments(U, torus)
        h = U.new_zeros(B * K, self.state_dim)
        ctx = []
        for t in range(1, T):
            h = self.gru(self._onehot(du[:, t]), h)
            step = (self._logits(h).argmax(-1) - self.max_du).to(U.dtype)
            if t < T - 1:
                ctx.append(U[:, t] + step)
        u, fut = U[:, T - 1], []
        for j in range(n_future):
            u = u + step
            fut.append(u)
            if j + 1 < n_future:
                h = self.gru(self._onehot(step), h)
                step = (self._logits(h).argmax(-1) - self.max_du).to(U.dtype)
        ctx = torch.stack(ctx, dim=1).view(B, K, T - 2, 2) if ctx else U.new_zeros(B, K, 0, 2)
        return ctx, torch.stack(fut, dim=1).view(B, K, n_future, 2)


class _LagAttention(nn.Module):
    """Causal self-attention over a slot's step sequence with a learned bias per head and lag."""

    def __init__(self, dim, heads, max_lag):
        super().__init__()
        self.heads, self.max_lag = heads, max_lag
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.lag_bias = nn.Parameter(torch.zeros(heads, max_lag))
        self.keep = False  # keep the last attention weights (for analysis)
        self.weights = None

    def forward(self, x):
        N, T, D = x.shape
        h, d = self.heads, D // self.heads
        q, k, v = self.qkv(x).view(N, T, 3, h, d).permute(2, 0, 3, 1, 4)
        lag = torch.arange(T, device=x.device)[:, None] - torch.arange(T, device=x.device)[None]
        bias = self.lag_bias[:, lag.clamp(0, self.max_lag - 1)].masked_fill(lag < 0, float("-inf"))
        att = ((q @ k.transpose(-1, -2)) * d ** -0.5 + bias).softmax(-1)
        if self.keep:
            self.weights = att.detach()  # (N, heads, T, T)
        return self.proj((att @ v).transpose(1, 2).reshape(N, T, D))


class AttnTokenHead(TokenHead):
    """TokenHead with a small causal transformer in place of the GRU: every step attends to the
    slot's whole increment history (lag-biased), so a periodic program can be continued by
    copying from one period back. Same tokens, loss, decoding, pan equivariance and frozen start."""

    def __init__(self, dim=64, depth=3, heads=4, max_du=8, max_lag=64):
        nn.Module.__init__(self)
        self.state_dim, self.max_du = dim, max_du
        n = 2 * max_du + 1
        self.embed = nn.Linear(2 * n, dim)
        self.blocks = nn.ModuleList()
        for _ in range(depth):
            self.blocks.append(nn.ModuleDict({
                "n1": nn.LayerNorm(dim), "att": _LagAttention(dim, heads, max_lag),
                "n2": nn.LayerNorm(dim),
                "mlp": nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))}))
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, 2 * n)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias.view(2, n)[:, max_du] = 1.0

    def _run(self, du):
        """du (N, S, 2) increments -> logits (N, S, 2, n): step s predicts the increment after it."""
        x = self.embed(self._onehot(du))
        for b in self.blocks:
            x = x + b["att"](b["n1"](x))
            x = x + b["mlp"](b["n2"](x))
        return self.out(self.norm(x)).view(*du.shape[:2], 2, 2 * self.max_du + 1)

    def loss(self, U, torus=None):
        B, K, T, _ = U.shape
        U = U.to(self.out.weight.dtype).reshape(B * K, T, 2)
        du = self.increments(U, torus)
        logits = self._run(du[:, 1:T - 1])  # steps 1..T-2 predict du[:, 2..T-1]
        target = du[:, 2:].round().long().clamp(-self.max_du, self.max_du) + self.max_du
        return F.cross_entropy(logits.flatten(0, 2), target.flatten())

    def forward(self, U, n_future, torus=None):
        B, K, T, _ = U.shape
        if T < 2:
            raise ValueError("the head needs at least two context frames")
        U = U.to(next(self.parameters()).dtype).reshape(B * K, T, 2)
        du = self.increments(U, torus)[:, 1:]  # steps 1..T-1
        steps = (self._run(du).argmax(-1) - self.max_du).to(U.dtype)  # (N, T-1, 2)
        ctx = U[:, 1:T - 1] + steps[:, :-1]
        u, fut, seq = U[:, T - 1], [], du
        step = steps[:, -1]
        for j in range(n_future):
            u = u + step
            fut.append(u)
            if j + 1 < n_future:
                seq = torch.cat([seq, step[:, None]], dim=1)
                step = (self._run(seq)[:, -1].argmax(-1) - self.max_du).to(U.dtype)
        return ctx.reshape(B, K, T - 2, 2), torch.stack(fut, dim=1).view(B, K, n_future, 2)


class HeadEnsemble(AttnTokenHead):
    """Attention token heads decoded together, e.g. the seeds of one recipe: every step takes
    the token with the highest mean log-probability over the members. Every member reads the
    same increments, so the ensemble keeps a head's pan equivariance and frozen start. Built
    from trained heads, not trained itself (scripts/eval_dynamics.py --head a.pth b.pth ...)."""

    def __init__(self, heads):
        nn.Module.__init__(self)
        if not heads or not all(isinstance(h, AttnTokenHead) for h in heads):
            raise ValueError("HeadEnsemble takes AttnTokenHeads")
        if len({h.max_du for h in heads}) != 1:
            raise ValueError("the members must share max_du")
        self.members = nn.ModuleList(heads)
        self.state_dim, self.max_du = heads[0].state_dim, heads[0].max_du

    def _run(self, du):
        return torch.stack([F.log_softmax(h._run(du), -1) for h in self.members]).mean(0)

    def loss(self, U, torus=None):
        raise NotImplementedError("train the members, then ensemble them")


class OscTokenHead(TokenHead):
    """LTA-style dynamics with a token read-out. A GRU encoder reads the slot's increments (one-hot
    and, divided by max_du, as numbers); after step t it gives rotation angles theta_t (one per
    block), a latent s_t (one 2-vector per block) and a code c_t. The velocity j steps ahead,
    as its offset from the current one, w_j = u_{t+j} - u_t, is read from the latent rotated j
    times,

        logits(w_j) = MLP(R(j theta_t) s_t, c_t, cos theta_t, sin theta_t),

    so the generation composes exactly, as LTA's transforms do, and the rollout is closed form in
    j: no forecast is fed back (no exposure bias), and one wrong token does not carry into the
    later velocities. The period is a continuous variable (theta), not a pattern to recall: the
    structure meant to interpolate between the trained periods, which AttnTokenHead does not
    (0-8% exact at H = 30 on held-out periods 8 and 10).

    The loss is the cross-entropy of w_j for j = 1..J from n_prefix random prefixes t >=
    min_prefix of each training sequence, plus every one-step forecast. A wrong theta wraps the
    phase j theta faster the larger j is, so the loss is a rugged function of theta at long
    horizons; J grows from 1 to horizon over the first half of training (set_progress), and the
    evaluation loss always uses the full horizon. Forecasts take the argmax. Differences only, so
    constant pans add to every forecast exactly; the output layer starts at zero with the bias
    on w = 0, so the untrained head is the frozen rollout."""

    def __init__(self, state_dim=128, blocks=4, code=32, hidden=128, max_du=8, horizon=30,
                 n_prefix=6, min_prefix=4):
        nn.Module.__init__(self)
        self.state_dim, self.max_du, self.blocks = state_dim, max_du, blocks
        self.horizon, self.n_prefix, self.min_prefix = horizon, n_prefix, min_prefix
        self.train_horizon = horizon
        n = 2 * max_du + 1
        self.gru = nn.GRUCell(2 * n + 2, state_dim)
        self.theta = nn.Linear(state_dim, blocks)
        self.s = nn.Linear(state_dim, 2 * blocks)
        self.code = nn.Linear(state_dim, code)
        self.mlp = nn.Sequential(nn.Linear(4 * blocks + code, hidden), nn.GELU(),
                                 nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 2 * n)
        nn.init.zeros_(self.out.weight)
        with torch.no_grad():
            self.out.bias.zero_()
            self.out.bias.view(2, n)[:, max_du] = 1.0

    def set_progress(self, p):
        """p in [0, 1], the share of training done: the training horizon grows to the full one
        by p = 0.5."""
        self.train_horizon = max(1, min(self.horizon, round(1 + (self.horizon - 1) * 2 * p)))

    def _encode(self, du):
        """du (N, T, 2) -> per step t = 1..T-1 (after reading du_t): angles (N, T-1, blocks),
        latents (N, T-1, blocks, 2), codes (N, T-1, code)."""
        N, T, _ = du.shape
        h = du.new_zeros(N, self.state_dim)
        hs = []
        for t in range(1, T):
            x = torch.cat([self._onehot(du[:, t]), du[:, t].to(h.dtype) / self.max_du], dim=-1)
            h = self.gru(x, h)
            hs.append(h)
        Hs = torch.stack(hs, dim=1)
        theta = torch.pi * torch.tanh(self.theta(Hs))
        return theta, self.s(Hs).view(N, T - 1, self.blocks, 2), self.code(Hs)

    def _read(self, theta, s, c, j):
        """theta (..., blocks), s (..., blocks, 2), c (..., code) and steps ahead j (J,) ->
        logits (..., J, 2, n) of the velocity offsets j steps after the encoded step."""
        ang = theta[..., None, :] * j.to(theta.dtype)[:, None]  # (..., J, blocks)
        cos, sin = ang.cos(), ang.sin()
        x, y = s[..., None, :, 0], s[..., None, :, 1]
        feats = torch.cat([cos * x - sin * y, sin * x + cos * y,
                           theta.cos()[..., None, :].expand_as(ang),
                           theta.sin()[..., None, :].expand_as(ang),
                           c[..., None, :].expand(*ang.shape[:-1], c.shape[-1])], dim=-1)
        return self.out(self.mlp(feats)).view(*ang.shape[:-1], 2, 2 * self.max_du + 1)

    def _token(self, w):
        return w.round().long().clamp(-self.max_du, self.max_du) + self.max_du

    def loss(self, U, torus=None):
        B, K, T, _ = U.shape
        U = U.to(self.out.weight.dtype).reshape(B * K, T, 2)
        du = self.increments(U, torus)
        N = du.shape[0]
        theta, s, c = self._encode(du[:, :T - 1])  # step t = 1..T-2 forecasts t + 1, ...
        one = self._read(theta, s, c, torch.ones(1, device=U.device))[..., 0, :, :]
        loss = F.cross_entropy(one.flatten(0, 2), self._token(du[:, 2:]).flatten())
        J = self.train_horizon if self.training else self.horizon
        lo = min(self.min_prefix, T - 2)
        gen = None if self.training else torch.Generator(U.device).manual_seed(0)  # fixed in eval
        t0 = torch.randint(lo, T - 1, (N, self.n_prefix), device=U.device, generator=gen)
        pick = lambda z: z.gather(1, (t0 - 1).view(N, -1, *([1] * (z.dim() - 2))).expand(
            -1, -1, *z.shape[2:]))
        j = torch.arange(1, J + 1, device=U.device)
        logits = self._read(pick(theta), pick(s), pick(c), j)  # (N, P, J, 2, n)
        tgt_t = t0[..., None] + j  # the step each forecast is for
        valid = tgt_t <= T - 1
        later = U.gather(1, tgt_t.clamp(max=T - 1).view(N, -1, 1).expand(-1, -1, 2)).view(
            N, self.n_prefix, J, 2)
        now = U.gather(1, t0[..., None].expand(-1, -1, 2))[:, :, None]
        tgt = self._token(torus_wrap(later - now, torus))
        ce = F.cross_entropy(logits.flatten(0, 3), tgt.flatten(), reduction="none").view(
            N, self.n_prefix, J, 2)
        return loss + (ce * valid[..., None]).sum() / (2 * valid.sum().clamp_min(1))

    def forward(self, U, n_future, torus=None):
        B, K, T, _ = U.shape
        if T < 2:
            raise ValueError("the head needs at least two context frames")
        U = U.to(self.out.weight.dtype).reshape(B * K, T, 2)
        du = self.increments(U, torus)
        theta, s, c = self._encode(du)  # steps 1..T-1
        one = self._read(theta[:, :-1], s[:, :-1], c[:, :-1], torch.ones(1, device=U.device))
        ctx = U[:, 1:T - 1] + (one[..., 0, :, :].argmax(-1) - self.max_du).to(U.dtype)
        j = torch.arange(1, n_future + 1, device=U.device)
        w = (self._read(theta[:, -1], s[:, -1], c[:, -1], j).argmax(-1)
             - self.max_du).to(U.dtype)  # (N, n_future, 2) offsets from the last velocity
        fut = U[:, T - 1:T] + w
        return ctx.reshape(B, K, T - 2, 2), fut.view(B, K, n_future, 2)


def head_from_state(state):
    """A saved token head's state dict -> the head it came from, with that state loaded."""
    if "theta.weight" in state:
        head = OscTokenHead(state["gru.weight_hh"].shape[1], state["theta.weight"].shape[0],
                            state["code.weight"].shape[0], state["out.weight"].shape[1])
    elif "gru.weight_hh" in state:
        head = TokenHead(state["gru.weight_hh"].shape[1])
    else:
        heads, max_lag = state["blocks.0.att.lag_bias"].shape
        head = AttnTokenHead(state["embed.weight"].shape[0],
                             sum(1 for k in state if k.endswith("att.lag_bias")), heads=heads,
                             max_lag=max_lag)
    head.load_state_dict(state)
    return head
