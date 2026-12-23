"""The learned transport (metransformer/transport.py) and MET with it."""
import torch

from metransformer.lift import MotionLift
from metransformer.model import METransformer
from metransformer.ops import torus_shift
from metransformer.transport import LearnedTransport, frequency_grid, odd_part


def band_limited(*shape):
    """Random maps with nothing at the self-conjugate rows and columns (DC kept), which an odd
    phase cannot move: there every transport is the identity."""
    x = torch.randn(*shape, dtype=torch.float64)
    X = torch.fft.fft2(x)
    H, W = shape[-2:]
    X[..., H // 2, :] = 0
    X[..., :, W // 2] = 0
    return torch.fft.ifft2(X).real


def translation_transport(H, W):
    """The learned transport with its generators set to the translation tables and A = I."""
    T = LearnedTransport(H, W, m=2).double()
    tables = odd_part(frequency_grid(H, W, torch.float64).permute(2, 0, 1))
    T.omega = lambda: tables
    with torch.no_grad():
        T.A.copy_(torch.eye(2, dtype=torch.float64))
    return T


def test_untrained_generators_are_the_identity():
    T = LearnedTransport(12, 10, m=3).double()
    with torch.no_grad():
        T.mlp[-1].weight.zero_()
    x = torch.randn(4, 2, 12, 10, dtype=torch.float64)
    d = torch.randint(-5, 6, (4, 2))
    assert (T(x, d) - x).abs().max() < 1e-12


def test_learned_transport_is_unitary_and_composes():
    torch.manual_seed(0)
    T = LearnedTransport(12, 12, m=3).double()
    with torch.no_grad():
        T.mlp[-1].weight.mul_(300.0)  # a transport far from the identity
    x = torch.randn(5, 3, 12, 12, dtype=torch.float64)
    d1, d2 = torch.randint(-3, 3, (5, 2)), torch.randint(-2, 3, (5, 2))
    y = T(x, d1)
    assert (y - x).abs().max() > 0.1
    assert (y.pow(2).sum(dim=(1, 2, 3)) / x.pow(2).sum(dim=(1, 2, 3)) - 1).abs().max() < 1e-10
    assert (T(T(x, d1), d2) - T(x, d1 + d2)).abs().max() < 1e-10


def test_translation_tables_are_the_torus_shift():
    """Generators set to (omega_x, omega_y) and A = I give the exact torus shift (away from the
    Nyquist row and column), for displacements beyond half the torus too (wrapped)."""
    T = translation_transport(12, 10)
    x = band_limited(6, 2, 12, 10)
    d = torch.tensor([[1, 0], [0, -1], [3, 2], [-4, 5], [11, -13], [-7, 9]])
    assert (T(x, d) - torus_shift(x, d)).abs().max() < 1e-10
    fit = T.translation_fit()
    assert abs(fit["r2"] - 1) < 1e-10
    assert (torch.tensor(fit["M"]) - torch.eye(2, dtype=torch.float64)).abs().max() < 1e-10


def test_transport_broadcasts_over_slots():
    torch.manual_seed(0)
    T = LearnedTransport(8, 8, m=2).double()
    with torch.no_grad():
        T.mlp[-1].weight.mul_(100.0)
    z = torch.randn(2, 1, 3, 4, 8, 8, dtype=torch.float64)  # (B, 1, T, D, H, W)
    P = torch.randint(-6, 7, (2, 3, 3, 2))  # (B, K, T, 2)
    out = T(z, P)
    assert out.shape == (2, 3, 3, 4, 8, 8)
    assert (out - T(z.expand(2, 3, 3, 4, 8, 8), P)).abs().max() < 1e-12


def test_met_with_learned_transport_trains():
    """MET with the learned transport runs forward and backward, and the frame loss reaches
    the generators and the map A."""
    torch.manual_seed(0)
    model = METransformer(MotionLift(2, "beam"), dim=8, depth=1, heads=2, mlp_hidden=8,
                          max_dist=4, decoder_hidden=8, transport=LearnedTransport(16, 16, 2))
    x = torch.rand(2, 6, 1, 16, 16)
    pred, aux = model(x[:, :4], 2)
    assert pred.shape == (2, 2, 1, 16, 16)
    (pred - x[:, 4:]).pow(2).mean().backward()
    t = model.transport
    assert t.A.grad is not None and t.A.grad.abs().sum() > 0
    assert t.mlp[-1].weight.grad.abs().sum() > 0


def test_met_lift_and_readout_use_the_transport():
    """With the transport set to the translation tables, MET's tokens (lift into the slot
    frames, by -P) and read-out (back to P) equal those of the exact shift on band-limited maps.
    (A whole forward pass differs: the network puts content on the Nyquist row and column,
    which no odd phase moves.)"""
    torch.manual_seed(0)
    kw = dict(dim=8, depth=1, heads=2, mlp_hidden=8, max_dist=4, decoder_hidden=8)
    ref = METransformer(MotionLift(2, "beam"), **kw).double()
    learned = METransformer(MotionLift(2, "beam"), transport=translation_transport(16, 16),
                            **kw).double()
    learned.load_state_dict(ref.state_dict(), strict=False)
    frames = band_limited(2, 3, 1, 16, 16)
    P = torch.randint(-20, 21, (2, 2, 3, 2))
    with torch.no_grad():
        assert (ref.tokens(frames, P) - learned.tokens(frames, P)).abs().max() < 1e-10
        y = band_limited(2, 2, 8, 16, 16)
        Pt = torch.randint(-20, 21, (2, 2, 2))
        for m in (ref, learned):
            m.slot_features = lambda v: v  # the per-pixel norm would add Nyquist content
        assert (ref.read(y, Pt) - learned.read(y, Pt)).abs().max() < 1e-10


def test_pair_loss_vanishes_for_translation_and_trains_the_identity():
    """Frames moved along paths P: the translation transport predicts frame t+g from frame t
    exactly (zero location loss); the untrained one does not, and the loss reaches A and the
    generators."""
    torch.manual_seed(0)
    x0 = band_limited(2, 1, 1, 12, 12)
    steps = torch.randint(-2, 3, (2, 1, 6, 2))
    steps[:, :, 0] = 0
    P = steps.cumsum(dim=2)  # (B, K=1, T, 2)
    frames = torus_shift(x0.expand(2, 6, 1, 12, 12), P[:, 0])  # (B, T, C, H, W)
    assert translation_transport(12, 12).pair_loss(frames, P) < 1e-20
    T = LearnedTransport(12, 12, m=3).double()
    loss = T.pair_loss(frames, P)
    assert loss > 1e-3
    loss.backward()
    assert T.A.grad.abs().sum() > 0 and T.mlp[-1].weight.grad.abs().sum() > 0


def test_transport_split_keeps_the_frame_loss_out_of_the_transport():
    """core_grad False: the frame loss trains the network but not the transport; the location
    loss still trains the transport."""
    torch.manual_seed(0)
    model = METransformer(MotionLift(2, "beam"), dim=8, depth=1, heads=2, mlp_hidden=8,
                          max_dist=4, decoder_hidden=8, transport=LearnedTransport(16, 16, 2))
    model.transport.core_grad = False
    x = torch.rand(2, 6, 1, 16, 16)
    pred, aux = model(x[:, :4], 2)
    (pred - x[:, 4:]).pow(2).mean().backward()
    t = model.transport
    assert t.A.grad is None and t.mlp[-1].weight.grad is None
    assert model.decoder[0].weight.grad.abs().sum() > 0
    t.pair_loss(x[:, :4], aux["P"]).backward()
    assert t.A.grad.abs().sum() > 0
