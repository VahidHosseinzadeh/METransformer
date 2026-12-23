"""Motion equivariance of the lifts and of the transformer, checked numerically."""
import pytest
import torch

from metransformer.lift import FlowLift, MotionLift, NoLift
from metransformer.model import METransformer, TemporalAttention
from metransformer.ops import torus_shift

H = W = 20
T = 7


def moving_objects(B=3, T=T, n=2, seed=0):
    """Textured squares moving with random, changing velocities on the torus, plus noise."""
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, T, 1, H, W, dtype=torch.float64)
    for _ in range(n):
        obj = torch.zeros(B, 1, H, W, dtype=torch.float64)
        obj[..., :6, :6] = torch.rand(B, 1, 6, 6, generator=g, dtype=torch.float64)
        vel = torch.randint(-2, 3, (B, T, 2), generator=g)
        pos = torch.randint(0, H, (B, 1, 2), generator=g) + vel.cumsum(1) - vel[:, :1]
        for t in range(T):
            x[:, t] += torus_shift(obj, pos[:, t])
    return x.clamp(0, 1) + 0.05 * torch.rand(x.shape, generator=g, dtype=torch.float64)


def random_motion(B, T, seed=1, v_max=6):
    """psi_t (B, T, 2): an arbitrary integer path, psi_0 included."""
    g = torch.Generator().manual_seed(seed)
    return torch.randint(-v_max, v_max + 1, (B, T, 2), generator=g).cumsum(1)


def act(psi, x):
    """(psi x)_t = psi_t . x_t, x: (B, T, C, H, W)."""
    return torus_shift(x, psi)


def continued(psi, steps):
    """psi continued past its end at its last velocity: psi_T .. psi_{T+steps-1}."""
    v = psi[:, -1] - psi[:, -2]
    return psi[:, -1:] + v[:, None] * torch.arange(1, steps + 1)[None, :, None]


def equal_on_torus(a, b):
    """Displacements are elements of Z_H x Z_W; phase correlation reports them in (-W/2, W/2]."""
    return bool(((a - b) % H == 0).all())


@pytest.mark.parametrize("pair_steps", [2, 4])
@pytest.mark.parametrize("velocity,template", [("track", "mean"), ("track", "min"), ("pair", "mean"),
                                               ("beam", "min")])
def test_velocity_obeys_the_gauge_law(velocity, template, pair_steps):
    x = moving_objects()
    psi = random_motion(x.shape[0], T)
    lift = MotionLift(2, velocity, template, decay=0.8, pair_steps=pair_steps)
    P, u, U = lift(x)
    Pm, um, Um = lift(act(psi, x))
    dpsi = psi[:, 1:] - psi[:, :-1]
    assert equal_on_torus(Um[:, :, 1:], U[:, :, 1:] + dpsi[:, None])
    assert equal_on_torus(Pm, P + (psi - psi[:, :1])[:, None])
    assert equal_on_torus(um, u + dpsi[:, None, -1])


def test_beam_finds_the_true_paths():
    """On two textured squares with changing velocities, the beam's paths explain the context
    at least as well as the true ones, and recover them."""
    g = torch.Generator().manual_seed(3)
    B, n = 4, 2
    x = torch.zeros(B, T, 1, H, W, dtype=torch.float64)
    vel = torch.randint(-2, 3, (B, n, T, 2), generator=g)
    vel[:, :, 0] = 0
    for i in range(n):
        obj = torch.zeros(B, 1, H, W, dtype=torch.float64)
        obj[..., :5, :5] = 0.3 + 0.7 * torch.rand(B, 1, 5, 5, generator=g, dtype=torch.float64)
        start = torch.tensor([[0, 0], [10, 10]])[i].expand(B, 2)
        pos = start[:, None] + vel[:, i].cumsum(1)
        for t in range(T):
            x[:, t] = torch.maximum(x[:, t], torus_shift(obj, pos[:, t]))
    lift = MotionLift(2, "beam")
    _, _, U = lift(x)
    _, E = lift._beam(x)
    true = vel.clone()
    f = x.mean(dim=2, keepdim=True)
    P = true.cumsum(2)
    A = torus_shift(f[:, None].expand(B, n, *f.shape[1:]), -P).amin(dim=2)
    rec = torus_shift(A[:, :, None].expand(B, n, T, *A.shape[2:]), P).max(dim=1).values
    E_true = (rec - f).pow(2).mean(dim=(1, 2, 3, 4))
    assert (E <= E_true + 1e-12).all()
    eq = lambda a, b: (a == b).flatten(1).all(dim=1)
    same = (eq(U[:, 0], true[:, 0]) & eq(U[:, 1], true[:, 1])) | \
           (eq(U[:, 0], true[:, 1]) & eq(U[:, 1], true[:, 0]))  # per sequence, up to a slot swap
    assert same.all()


def make_model(lift, attn="pixel"):
    torch.manual_seed(0)
    model = METransformer(lift, dim=16, depth=2, heads=4, mlp_hidden=16, attn=attn, max_dist=4)
    return model.double().eval()


@pytest.mark.parametrize("attn", ["pixel", "frame"])
@pytest.mark.parametrize("velocity", ["track", "pair", "beam"])
def test_motion_equivariant_transformer(velocity, attn):
    x = moving_objects()
    psi = random_motion(x.shape[0], T, seed=2)
    model = make_model(MotionLift(2, velocity), attn)
    with torch.no_grad():
        pred, _ = model(x, pred_len=5)
        pred_m, _ = model(act(psi, x), pred_len=5)
    expected = act(continued(psi, 5), pred)
    assert (pred_m - expected).abs().max() < 1e-10


@pytest.mark.parametrize("state_template", ["dec", "nmean", "mean"])
@pytest.mark.parametrize("pair_steps", [2, 4])
def test_state_tracking_is_motion_equivariant(state_template, pair_steps):
    """Slot-state velocities obey the gauge law and the predictions transform with the motion.
    The norm's affine is randomised: at initialisation the 'nmean' template is zero."""
    x = moving_objects()
    psi = random_motion(x.shape[0], T, seed=2)
    model = make_model(MotionLift(2, "state", pair_steps=pair_steps, state_template=state_template))
    with torch.no_grad():
        model.norm.weight.normal_()
        model.norm.bias.normal_()
        pred, aux = model(x, pred_len=5)
        pred_m, aux_m = model(act(psi, x), pred_len=5)
    dpsi = psi[:, 1:] - psi[:, :-1]
    assert equal_on_torus(aux_m["U"][:, :, 1:], aux["U"][:, :, 1:] + dpsi[:, None])
    assert (pred_m - act(continued(psi, 5), pred)).abs().max() < 1e-10


def test_state_lift_without_state_steps_is_the_pair_lift():
    """With every step before pair_steps, the frame-by-frame context pass reproduces the
    parallel pass of the 'pair' lift: same velocities, same slot outputs and predictions."""
    x = moving_objects()
    with torch.no_grad():
        p1, a1 = make_model(MotionLift(2, "state", pair_steps=T + 1))(x, 4, return_slots=True)
        p2, a2 = make_model(MotionLift(2, "pair"))(x, 4, return_slots=True)
    assert torch.equal(a1["U"], a2["U"])
    assert (a1["slot_h"] - a2["slot_h"]).abs().max() < 1e-10
    assert (p1 - p2).abs().max() < 1e-10


def test_state_velocity_correlates_the_previous_slot_output():
    """U_t of every slot is the phase correlation of its output at t-1, placed at P_{t-1},
    against X_t."""
    x = moving_objects()
    model = make_model(MotionLift(2, "state", pair_steps=2))
    with torch.no_grad():
        _, aux = model(x, pred_len=2, return_slots=True)
        h, P, U = aux["slot_h"], aux["paths"], aux["U"]
        for t in range(2, T):
            u = model.lift.step(x, U, t, P[:, :, t - 1], model.state_template(h[:, :, t - 1]))
            assert torch.equal(u, U[:, :, t])


def test_state_tracking_backward():
    """Training through the frame-by-frame context: every parameter gets a gradient, and
    checkpointing the blocks does not change it."""
    x = moving_objects()
    model = make_model(MotionLift(2, "state", pair_steps=2)).train()
    grads = []
    for checkpoint in (False, True):
        model.checkpoint = checkpoint
        model.zero_grad()
        pred, _ = model(x[:, :5], pred_len=2)
        (pred - x[:, 5:7]).pow(2).mean().backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    assert all(g.abs().sum() > 0 for g in grads[0])
    assert all((a - b).abs().max() < 1e-12 for a, b in zip(*grads))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_motion_equivariance_on_cuda_float32():
    """In float32 proper. With TF32 convolutions and matmuls (the CUDA default on Ampere,
    used in training) the two sides agree to about 1e-4 instead."""
    flags = torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        x = moving_objects().float().cuda()
        psi = random_motion(x.shape[0], T, seed=2).cuda()
        model = make_model(MotionLift(2)).float().cuda()
        with torch.no_grad():
            pred, _ = model(x, pred_len=5)
            pred_m, _ = model(act(psi, x), pred_len=5)
    finally:
        torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32 = flags
    v = psi[:, -1] - psi[:, -2]
    future = psi[:, -1:] + v[:, None] * torch.arange(1, 6, device=x.device)[None, :, None]
    assert (pred_m - act(future, pred)).abs().max() < 1e-5


@pytest.mark.parametrize("lift", [NoLift(), FlowLift(1), MotionLift(2), MotionLift(2, "beam")])
def test_global_translation_equivariance(lift):
    x = moving_objects()
    g = torch.tensor([[5, -3], [0, 7], [-11, 2]])[:, None].expand(-1, T, -1)
    model = make_model(lift)
    with torch.no_grad():
        pred, _ = model(x, pred_len=3)
        pred_g, _ = model(act(g, x), pred_len=3)
    assert (pred_g - act(g[:, :3], pred)).abs().max() < 1e-10


def test_plain_transformer_is_not_motion_equivariant():
    x = moving_objects()
    psi = random_motion(x.shape[0], T, seed=2)
    model = make_model(NoLift())
    with torch.no_grad():
        pred, _ = model(x, pred_len=3)
        pred_m, _ = model(act(psi, x), pred_len=3)
    assert (pred_m - act(continued(psi, 3), pred)).abs().max() > 1e-3


@pytest.mark.parametrize("lift", [NoLift(), FlowLift(1), MotionLift(2),
                                  MotionLift(2, "state", pair_steps=2)])
def test_cached_rollout_matches_parallel_pass(lift):
    """The rollout (KV cache, one frame per step) equals one causal pass over the context
    followed by the fed-back predictions."""
    x = moving_objects()
    model = make_model(lift)
    with torch.no_grad():
        pred, aux = model(x, pred_len=4)
        P, u = aux["P"], aux["U"][:, :, -1]
        P_roll = P[:, :, -1:] + u[:, :, None] * torch.arange(1, 5)[None, None, :, None]
        frames = torch.cat([x, pred[:, :-1]], dim=1)
        paths = torch.cat([P, P_roll[:, :, :-1]], dim=2)
        h, _ = model.transformer(model.tokens(frames, paths))
        h = h.view(x.shape[0], P.shape[1], frames.shape[1], *h.shape[2:])
        parallel = model.read(h[:, :, T - 1:], P_roll)
    assert (parallel - pred).abs().max() < 1e-10


@pytest.mark.parametrize("attn", ["pixel", "frame"])
def test_chunked_cache_and_checkpointing(attn):
    """Training keeps the cache in chunks and may checkpoint the blocks; neither changes the
    predictions (merged cache without gradients) or the gradients."""
    x = moving_objects()
    model = make_model(MotionLift(2), attn)
    with torch.no_grad():
        ref, _ = model(x, pred_len=4)
    grads = []
    for checkpoint in (False, True):
        model.checkpoint = checkpoint
        model.zero_grad()
        pred, _ = model(x, pred_len=4)
        assert (pred - ref).abs().max() < 1e-12
        pred.pow(2).sum().backward()
        grads.append([p.grad.clone() for p in model.parameters()])
    assert all((a - b).abs().max() < 1e-12 for a, b in zip(*grads))


@pytest.mark.parametrize("mode", ["pixel", "frame"])
def test_attention_matches_reference(mode):
    """TemporalAttention against a direct implementation: causal softmax attention along
    time, per pixel or per frame, with the lag bias."""
    torch.manual_seed(0)
    att = TemporalAttention(8, 2, mode=mode, max_dist=3).double()
    with torch.no_grad():
        att.time_bias.normal_()
    x = torch.randn(2, 5, 8, 4, 3, dtype=torch.float64)
    N, T, C, H, W = x.shape
    q, k, v = att.qkv(x.reshape(N * T, C, H, W)).view(N, T, 3, 2, 4, H * W).unbind(2)
    bias = torch.stack([torch.stack([att.time_bias[:, min(t - s, 2)] if s <= t
                                     else torch.full((2,), float("-inf"), dtype=x.dtype)
                                     for s in range(T)], -1) for t in range(T)], -2)  # (h, T, T)
    if mode == "pixel":
        logits = torch.einsum("nthdp,nshdp->nhpts", q, k) / 2.0 + bias[:, None]
        out = torch.einsum("nhpts,nshdp->nthdp", logits.softmax(-1), v)
    else:
        logits = torch.einsum("nthdp,nshdp->nhts", q, k) / (4 * H * W) ** 0.5 + bias
        out = torch.einsum("nhts,nshdp->nthdp", logits.softmax(-1), v)
    ref = att.proj(out.reshape(N * T, C, H, W)).view(N, T, C, H, W)
    with torch.no_grad():
        got, _ = att(x)
    assert (got - ref).abs().max() < 1e-12


def test_attention_is_causal():
    x = moving_objects()
    model = make_model(NoLift())
    x2 = x.clone()
    x2[:, -1] = torch.rand_like(x2[:, -1])
    with torch.no_grad():
        _, aux = model(x, pred_len=1, context_predictions=True)
        _, aux2 = model(x2, pred_len=1, context_predictions=True)
    assert torch.equal(aux["context_pred"], aux2["context_pred"])


@pytest.mark.parametrize("lift", [NoLift(), MotionLift(2)])
def test_returned_slots_reproduce_the_rollout(lift):
    """slot_h at time t, read at paths[t + 1], is the prediction of frame t + 1."""
    x = moving_objects()
    model = make_model(lift)
    with torch.no_grad():
        pred, _ = model(x, pred_len=4)
        pred_s, aux = model(x, pred_len=4, return_slots=True)
        h, paths = aux["slot_h"], aux["paths"]
        assert h.shape[2] == T + 3 and paths.shape[2] == T + 4
        reread = model.read(h[:, :, T - 1:], paths[:, :, T:])
    assert torch.equal(pred, pred_s)
    assert (reread - pred).abs().max() < 1e-12


# ---- the patch core (metransformer/vit.py) ----

from metransformer.vit import PatchMETransformer  # noqa: E402


def make_patch_model(lift, pos="rel", patch=4):
    torch.manual_seed(0)
    model = PatchMETransformer(lift, image_size=H, patch=patch, dim=16, depth=2, heads=4,
                               mlp_hidden=16, pos=pos, pix_dim=4, max_dist=4)
    with torch.no_grad():  # zero-initialized biases would make the position tests vacuous
        for name, p in model.named_parameters():
            if "rel_bias" in name or "pos_embed" in name or "time_bias" in name:
                p.normal_()
    return model.double().eval()


@pytest.mark.parametrize("pos", ["rel", "abs", "none"])
@pytest.mark.parametrize("velocity", ["track", "beam"])
def test_patch_core_is_motion_equivariant(velocity, pos):
    """psi_0 = 0: the slot frames do not change, so the predictions transform with psi exactly,
    whatever the position encoding."""
    x = moving_objects()
    psi = random_motion(x.shape[0], T, seed=2)
    psi = psi - psi[:, :1]
    model = make_patch_model(MotionLift(2, velocity), pos)
    with torch.no_grad():
        pred, _ = model(x, pred_len=5)
        pred_m, _ = model(act(psi, x), pred_len=5)
    assert (pred_m - act(continued(psi, 5), pred)).abs().max() < 1e-10


def test_patch_core_global_translations():
    """Relative position bias: equivariant to global shifts by whole patches. Absolute
    position embedding: not even to those. Off the patch lattice: not equivariant."""
    x = moving_objects()
    lattice = torch.tensor([[4, -8], [0, 12], [-16, 4]])[:, None].expand(-1, T, -1)
    off = torch.tensor([[1, 0], [0, 3], [-2, 5]])[:, None].expand(-1, T, -1)
    err = {}
    for pos in ("rel", "abs"):
        model = make_patch_model(MotionLift(2), pos)
        with torch.no_grad():
            pred, _ = model(x, pred_len=3)
            for name, g in (("lattice", lattice), ("off", off)):
                pred_g, _ = model(act(g, x), pred_len=3)
                err[pos, name] = (pred_g - act(g[:, :3], pred)).abs().max().item()
    assert err["rel", "lattice"] < 1e-10
    assert err["abs", "lattice"] > 1e-6
    assert err["rel", "off"] > 1e-6


def test_patch_core_cached_rollout_matches_parallel_pass():
    x = moving_objects()
    model = make_patch_model(MotionLift(2))
    with torch.no_grad():
        pred, aux = model(x, pred_len=4)
        P, u = aux["P"], aux["U"][:, :, -1]
        P_roll = P[:, :, -1:] + u[:, :, None] * torch.arange(1, 5)[None, None, :, None]
        frames = torch.cat([x, pred[:, :-1]], dim=1)
        paths = torch.cat([P, P_roll[:, :, :-1]], dim=2)
        h, _ = model.transformer(model.tokens(frames, paths))
        h = h.view(x.shape[0], P.shape[1], frames.shape[1], *h.shape[2:])
        parallel = model.read(h[:, :, T - 1:], P_roll)
    assert (parallel - pred).abs().max() < 1e-10


def test_patch_core_backward_and_causality():
    x = moving_objects()
    model = make_patch_model(MotionLift(2)).train()
    pred, _ = model(x[:, :5], pred_len=2)
    (pred - x[:, 5:7]).pow(2).mean().backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    model.eval()
    x2 = x.clone()
    x2[:, -1] = torch.rand_like(x2[:, -1])
    nolift = make_patch_model(NoLift())
    with torch.no_grad():
        _, a1 = nolift(x, pred_len=1, context_predictions=True)
        _, a2 = nolift(x2, pred_len=1, context_predictions=True)
    assert torch.equal(a1["context_pred"], a2["context_pred"])


# ---- the learned peak picker (velocity 'learned') ----

def make_learned_model(core="conv"):
    torch.manual_seed(0)
    lift = MotionLift(2, "learned", pair_steps=2)
    model = (make_patch_model(lift) if core == "patch" else make_model(lift))
    with torch.no_grad():  # a non-trivial picker: the last layer starts at zero
        for p in model.lift.picker.parameters():
            p.normal_(0, 0.3)
    return model


@pytest.mark.parametrize("core", ["conv", "patch"])
def test_learned_velocity_obeys_the_gauge_law(core):
    x = moving_objects()
    psi = random_motion(x.shape[0], T, seed=2)
    if core == "patch":
        psi = psi - psi[:, :1]  # the patch core needs psi_0 = 0
    model = make_learned_model(core)
    with torch.no_grad():
        pred, aux = model(x, pred_len=4)
        pred_m, aux_m = model(act(psi, x), pred_len=4)
    dpsi = psi[:, 1:] - psi[:, :-1]
    assert equal_on_torus(aux_m["U"][:, :, 1:], aux["U"][:, :, 1:] + dpsi[:, None])
    assert (pred_m - act(continued(psi, 4), pred)).abs().max() < 1e-10
    # the logits are the surfaces' translates
    H_, W_ = x.shape[-2:]
    assert aux["vel_logits"].shape == (x.shape[0], 2, T - 2, H_ * W_)


def test_learned_velocity_is_the_argmax_and_trains_picker_and_network():
    from moving_mnist.train import velocity_ce
    x = moving_objects()
    model = make_learned_model().train()
    pred, aux = model(x[:, :6], pred_len=2)
    lg, U = aux["vel_logits"], aux["U"]
    assert torch.equal(MotionLift.logits_to_velocity(lg.detach(), H, W), U[:, :, 2:6])
    motion = torch.randint(-2, 3, (x.shape[0], 7, 2, 2))
    loss = velocity_ce(lg, motion, 2, H, W)
    model.zero_grad()
    loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.lift.picker.parameters())
    # through the template (the decoded slot output), the velocity loss reaches the network
    assert model.decoder[0].weight.grad.abs().sum() > 0
    assert model.blocks[0].attn.qkv.weight.grad.abs().sum() > 0


def test_velocity_ce_is_permutation_invariant_and_zero_for_peaked_true_logits():
    from moving_mnist.train import velocity_ce
    B, S = 3, 4
    g = torch.Generator().manual_seed(0)
    motion = torch.randint(-2, 3, (B, S + 2, 2, 2), generator=g)
    idx = MotionLift.velocity_to_index(motion[:, 1:1 + S].long(), H, W)  # (B, S, N): t0 = 2
    logits = torch.full((B, 2, S, H * W), -1e4)
    for b in range(B):
        for k, n in ((0, 1), (1, 0)):  # slot 0 follows digit 1: the swapped assignment
            logits[b, k, torch.arange(S), idx[b, :, n]] = 1e4
    assert velocity_ce(logits, motion, 2, H, W).item() < 1e-6
    v = MotionLift.logits_to_velocity(logits, H, W)
    assert torch.equal(v[:, 0], motion[:, 1:1 + S, 1]) and torch.equal(v[:, 1], motion[:, 1:1 + S, 0])


def test_loss_split_keeps_the_velocity_loss_in_the_picker():
    """--vel_detach_template: the velocity loss trains the picker and nothing else."""
    from moving_mnist.train import velocity_ce
    x = moving_objects()
    model = make_learned_model().train()
    model.lift.detach_template = True
    pred, aux = model(x[:, :6], pred_len=2)
    motion = torch.randint(-2, 3, (x.shape[0], 7, 2, 2))
    model.zero_grad()
    velocity_ce(aux["vel_logits"], motion, 2, H, W).backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.lift.picker.parameters())
    others = [p for n, p in model.named_parameters() if not n.startswith("lift.")]
    assert all(p.grad is None or p.grad.abs().sum() == 0 for p in others)


# --- the velocity head (metransformer/dynamics.py): forecasts past the context -------------------

from metransformer.dynamics import (AttnTokenHead, HeadEnsemble, OscillatorHead,  # noqa: E402
                                    OscTokenHead, TokenHead, VelocityDynamicsHead,
                                    head_from_state, integer_steps)


def make_head(kind="gru", inputs="du", trained=True):
    """A velocity head; trained=True gives its output layer random weights (an untrained head
    outputs zero increments: the frozen rollout)."""
    if kind == "gru":
        head = VelocityDynamicsHead(8, inputs)
        out = head.out
    elif kind == "osc":
        head = OscillatorHead(8, 3)
        out = head.C
    elif kind == "token":
        head = TokenHead(8)
        out = head.out
    elif kind == "osctok":
        head = OscTokenHead(8, 2, 4, 16, horizon=6)
        out = head.out
    else:
        head = AttnTokenHead(16, 2)
        out = head.out
    if trained:
        torch.nn.init.normal_(out.weight, std=2.0)
        if out.bias is not None:
            torch.nn.init.normal_(out.bias, std=0.5)
    return head


def make_head_model(velocity="beam", inputs="du", trained=True, seed=0, kind="gru"):
    torch.manual_seed(seed)
    head = make_head(kind, inputs, trained)
    model = METransformer(MotionLift(2, velocity), dim=16, depth=2, heads=4, mlp_hidden=16,
                          max_dist=4, dynamics=head)
    return model.double().eval()


def pan_path(B, T, v):
    """A camera pan at constant velocity v: psi_t = t * v."""
    return torch.arange(T)[None, :, None] * torch.tensor(v)[None, None].expand(B, 1, 2)


@pytest.mark.parametrize("kind", ["gru", "osc", "token", "attn", "osctok"])
def test_head_du_is_equivariant_to_constant_pans(kind):
    """Increment inputs: a velocity added to every measured velocity (t >= 1) is added to every
    forecast."""
    torch.manual_seed(0)
    head = make_head_model(kind=kind).dynamics
    U = torch.randint(-3, 4, (3, 2, 9, 2))
    U[:, :, 0] = 0
    v = torch.tensor([2, -1])
    Uv = U.clone()
    Uv[:, :, 1:] += v
    with torch.no_grad():
        ctx, fut = head(U, 6)
        ctx_v, fut_v = head(Uv, 6)
    assert (ctx_v - ctx - v).abs().max() < 1e-12 and (fut_v - fut - v).abs().max() < 1e-12
    assert ctx.abs().max() > 0.5  # the head is not trivial


def test_head_du_u_is_not_pan_equivariant():
    head = make_head_model(inputs="du_u").dynamics
    U = torch.randint(-3, 4, (3, 2, 9, 2))
    U[:, :, 0] = 0
    Uv = U.clone()
    Uv[:, :, 1:] += torch.tensor([2, -1])
    with torch.no_grad():
        assert (head(Uv, 6)[1] - head(U, 6)[1] - torch.tensor([2, -1])).abs().max() > 1e-3


def test_integer_steps_rounds_positions_and_commutes_with_integer_shifts():
    fut = torch.tensor([[0.4, 0.4, 0.4, 0.4, 1.5]]).T[None]  # (1, 5, 1)
    assert integer_steps(fut).squeeze().tolist() == [0, 1, 0, 1, 1]  # positions 0, 1, 1, 2, 3
    f = torch.randn(4, 3, 7, 2) * 3
    assert (integer_steps(f + 2) - integer_steps(f) == 2).all()


@pytest.mark.parametrize("velocity,kind", [("track", "gru"), ("beam", "gru"), ("beam", "osc"),
                                           ("beam", "token"), ("beam", "attn"),
                                           ("beam", "osctok")])
def test_met_with_head_is_equivariant_to_constant_pans(velocity, kind):
    """The model's rollout with forecast velocities follows a constant pan."""
    x = moving_objects()
    psi = pan_path(x.shape[0], T, (3, -2))
    model = make_head_model(velocity, kind=kind)
    with torch.no_grad():
        pred, aux = model(x, pred_len=5)
        pred_m, _ = model(act(psi, x), pred_len=5)
    assert (aux["vel_forecast"] - aux["U"][:, :, -1:]).abs().max() > 0.5  # not the frozen rollout
    assert (pred_m - act(continued(psi, 5), pred)).abs().max() < 1e-10


@pytest.mark.parametrize("kind", ["gru", "osc", "token", "attn", "osctok"])
def test_untrained_head_is_the_frozen_rollout(kind):
    x = moving_objects()
    model = make_head_model(trained=False, kind=kind)
    with torch.no_grad():
        pred, aux = model(x, pred_len=5)
        frozen, _ = model(x, pred_len=5, rollout="frozen")
    assert torch.equal(pred, frozen)
    assert torch.equal(aux["vel_forecast"], aux["U"][:, :, -1:].double().expand(-1, -1, 5, -1))


def test_measured_rollout_reads_the_future_paths():
    """future: the paths come from one lift pass over context and future; for a causal lift
    (track) the context part is the context-only lift's, so the frozen rollout is unchanged."""
    x = moving_objects(T=T + 4)
    ctx, fut = x[:, :T], x[:, T:]
    model = make_head_model("track")
    with torch.no_grad():
        pred, aux = model(ctx, 4, future=fut)
        _, _, U_full = model.lift(x)
        frozen_f, _ = model(ctx, 4, future=fut, rollout="frozen")
        frozen, _ = model(ctx, 4, rollout="frozen")
        _, aux_r = model(ctx, 4, future=fut, return_slots=True)
    assert torch.equal(aux["vel_measured"], U_full)
    assert torch.equal(frozen_f, frozen)
    assert torch.equal(aux_r["paths"][:, :, T:], U_full.cumsum(2)[:, :, T:])
    assert aux["vel_ctx_forecast"].shape == (x.shape[0], 2, T - 2, 2)
    assert aux["vel_forecast"].shape == (x.shape[0], 2, 4, 2)


def test_location_and_shape_losses_reach_disjoint_parameters():
    """With measured placements, the frame loss trains the network only and the forecast loss
    the head only."""
    x = moving_objects(T=T + 4)
    model = make_head_model().train()
    pred, aux = model(x[:, :T], 4, future=x[:, T:])
    fc = torch.cat([aux["vel_ctx_forecast"], aux["vel_forecast"]], dim=2)
    loc = torch.nn.functional.smooth_l1_loss(fc, aux["vel_measured"][:, :, 2:].double())
    assert model.dynamics is not None
    head = set(model.dynamics.parameters())
    core = [p for p in model.parameters() if p not in head]
    g_frame = torch.autograd.grad(pred.pow(2).mean(), core + list(head), allow_unused=True)
    assert all(g is None for g in g_frame[len(core):])
    assert any(g is not None and g.abs().max() > 0 for g in g_frame[:len(core)])
    g_loc = torch.autograd.grad(loc, core + list(head), allow_unused=True)
    assert all(g is None for g in g_loc[:len(core)])
    assert any(g is not None and g.abs().max() > 0 for g in g_loc[len(core):])


def test_head_reads_increments_on_the_torus():
    """A measured velocity that wraps around (8 + 3 = -9 on a 20 px torus) changes the forecasts
    by multiples of the frame size only."""
    head = make_head_model().dynamics
    U = torch.randint(-3, 4, (3, 2, 9, 2))
    U[:, :, 0] = 0
    U[:, :, 4] = torch.tensor([8, -7])
    Uv = U.clone()
    Uv[:, :, 1:] += torch.tensor([3, -4])
    Uv = (Uv + 10) % 20 - 10  # phase correlation's range on the torus
    assert (Uv[:, :, 4] != U[:, :, 4] + torch.tensor([3, -4])).all()  # it did wrap
    with torch.no_grad():
        for torus, ok in (((20, 20), True), (None, False)):
            ctx, fut = head(U, 6, torus)
            ctx_v, fut_v = head(Uv, 6, torus)
            d = torch.cat([ctx_v - ctx, fut_v - fut], dim=2) - torch.tensor([3, -4])
            wrapped = (d - 20 * (d / 20).round()).abs().max() < 1e-9
            assert wrapped == ok


def test_token_head_loss_trains_the_head_only():
    """The token head's location loss is its teacher-forced cross-entropy on the measured paths:
    it reaches the head's parameters only."""
    x = moving_objects(T=T + 4)
    model = make_head_model(kind="token").train()
    _, aux = model(x[:, :T], 4, future=x[:, T:])
    loc = model.dynamics.loss(aux["vel_measured"], (W, H))
    head = set(model.dynamics.parameters())
    params = [p for p in model.parameters() if p not in head] + list(head)
    g = torch.autograd.grad(loc, params, allow_unused=True)
    n_core = len(params) - len(head)
    assert all(gi is None for gi in g[:n_core])
    assert all(gi is not None for gi in g[n_core:])


def test_head_ensemble_of_one_is_the_head_and_keeps_pans():
    """An ensemble of one head decodes as the head; an ensemble of two adds a constant pan to
    every forecast, as each member does."""
    torch.manual_seed(0)
    a, b = make_head("attn").double().eval(), make_head("attn").double().eval()
    U = torch.randint(-3, 4, (3, 2, 9, 2))
    U[:, :, 0] = 0
    with torch.no_grad():
        assert all(torch.equal(x, y) for x, y in zip(a(U, 6), HeadEnsemble([a])(U, 6)))
        ens = HeadEnsemble([a, b]).eval()
        ctx, fut = ens(U, 6)
        v = torch.tensor([2, -1])
        Uv = U.clone()
        Uv[:, :, 1:] += v
        ctx_v, fut_v = ens(Uv, 6)
    assert (ctx_v - ctx - v).abs().max() < 1e-12 and (fut_v - fut - v).abs().max() < 1e-12
    assert ctx.abs().max() > 0.5


@pytest.mark.parametrize("kind", ["token", "attn", "attn_short", "osctok"])
def test_saved_token_head_is_rebuilt_from_its_state(kind):
    torch.manual_seed(0)
    head = AttnTokenHead(16, 2, max_lag=4).eval() if kind == "attn_short" else make_head(kind).eval()
    again = head_from_state(head.state_dict()).eval()
    U = torch.randint(-3, 4, (2, 2, 9, 2)).double()
    with torch.no_grad():
        a, b = head.double()(U, 4), again.double()(U, 4)
    assert type(again) is type(head)
    assert all(torch.equal(x, y) for x, y in zip(a, b))
