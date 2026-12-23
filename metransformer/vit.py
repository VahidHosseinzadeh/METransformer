"""A patch-token core for the motion equivariant transformer (ViT in the slot frames).

The lift is unchanged and acts in pixel space: slot k sees frame t translated by -P^k_t. Each
slot frame is then cut into p x p patches, and every patch becomes one token (a linear map of
its pixels), so a frame is (H/p) x (W/p) tokens instead of H x W pixel vectors. A block applies,
with pre-norms and residuals,

  temporal attention  each patch position attends to its own past, causally, with MET's lag
                      bias (TemporalAttention, pixel mode, on the patch grid): in the slot frame
                      the slot's object stands still, so this is attention along its motion path
  spatial attention   the tokens of one frame attend to each other, with a learned bias per head
                      and patch offset on the patch torus (relative position), or a learned
                      absolute position embedding added to the tokens ('abs')
  MLP                 per token

To predict frame t+1, each slot's output tokens are normalized and mapped back to a pixel feature
map (a linear map per token and a pixel shuffle), moved to P^k_{t+1}, max-pooled over the slots
and decoded by MET's convolutional decoder. Rollout and key/value cache are METransformer's.

Equivariance: a motion psi with psi_0 = 0 leaves the slot frames unchanged (lift.py), so the
predictions transform with psi exactly, whatever the core. A global translation by a multiple
of p moves the patch grid by whole patches, which the relative bias commutes with; other global
translations change the patches, so the core is equivariant to them only approximately.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import METransformer, TemporalAttention
from .ops import ChannelNorm, circular_conv, torus_shift


class SpatialAttention(nn.Module):
    """Multi-head self-attention among the tokens of one frame. x: (N, T, C, h, w)."""

    def __init__(self, dim, heads, grid, rel_bias=True):
        super().__init__()
        if dim % heads:
            raise ValueError(f"dim {dim} is not divisible by heads {heads}")
        self.heads, self.grid = heads, grid
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        h, w = grid
        if rel_bias:
            self.rel_bias = nn.Parameter(torch.zeros(heads, h, w))
            iy, ix = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
            iy, ix = iy.reshape(-1), ix.reshape(-1)
            dy = (iy[:, None] - iy[None, :]) % h
            dx = (ix[:, None] - ix[None, :]) % w
            self.register_buffer("rel_index", dy * w + dx, persistent=False)  # (S, S)
        else:
            self.rel_bias = None

    def forward(self, x):
        N, T, C, h, w = x.shape
        S, nh, d = h * w, self.heads, C // self.heads
        tok = x.reshape(N * T, C, S).transpose(1, 2)  # (NT, S, C)
        q, k, v = self.qkv(tok).view(N * T, S, 3, nh, d).permute(2, 0, 3, 1, 4).unbind(0)
        logits = (q @ k.transpose(-1, -2)) * d ** -0.5  # (NT, nh, S, S)
        if self.rel_bias is not None:
            logits = logits + self.rel_bias.view(nh, S)[:, self.rel_index]
        out = logits.softmax(dim=-1) @ v  # (NT, nh, S, d)
        out = self.proj(out.transpose(1, 2).reshape(N * T, S, C))
        return out.transpose(1, 2).reshape(N, T, C, h, w)


class ViTBlock(nn.Module):
    def __init__(self, dim, heads, mlp_hidden, grid, rel_bias=True, max_dist=16, window=None):
        super().__init__()
        self.norm_t = ChannelNorm(dim)
        self.attn = TemporalAttention(dim, heads, mode="pixel", max_dist=max_dist, window=window)
        self.norm_s = ChannelNorm(dim)
        self.attn_s = SpatialAttention(dim, heads, grid, rel_bias)
        self.norm_m = ChannelNorm(dim)
        self.mlp = nn.Sequential(circular_conv(dim, mlp_hidden, 1), nn.GELU(),
                                 circular_conv(mlp_hidden, dim, 1))

    def forward(self, x, cache=None, t0=0):
        a, cache = self.attn(self.norm_t(x), cache, t0)
        x = x + a
        x = x + self.attn_s(self.norm_s(x))
        N, T, C, h, w = x.shape
        x = x + self.mlp(self.norm_m(x).reshape(N * T, C, h, w)).view(N, T, C, h, w)
        return x, cache


class PatchMETransformer(METransformer):
    """METransformer with a patch-token core: lift in pixels, patchify, ViT blocks, unpatchify,
    then MET's read-out (norm, move, max over slots, decoder) and rollout."""

    def __init__(self, lift, image_size=36, in_channels=1, patch=4, dim=64, depth=2, heads=4,
                 mlp_hidden=128, pos="rel", pix_dim=16, max_dist=16, window=None,
                 slot_reduce="max", decoder_hidden=32, detach_feedback=False, checkpoint=False,
                 dynamics=None):
        nn.Module.__init__(self)
        if image_size % patch:
            raise ValueError(f"image size {image_size} is not a multiple of the patch {patch}")
        if pos not in ("rel", "abs", "none"):
            raise ValueError(f"unknown position encoding {pos!r}")
        if slot_reduce not in ("max", "mean", "sum"):
            raise ValueError(f"unknown slot_reduce {slot_reduce!r}")
        self.lift = lift
        self.dynamics = dynamics
        self.transport = None  # the read-out (METransformer.read) uses the exact shift
        self.slot_reduce = slot_reduce
        self.detach_feedback = detach_feedback
        self.checkpoint = checkpoint
        self.patch, self.pix_dim = patch, pix_dim
        grid = (image_size // patch, image_size // patch)
        self.embed = nn.Conv2d(in_channels, dim, patch, stride=patch)
        self.pos_embed = nn.Parameter(torch.zeros(dim, *grid)) if pos == "abs" else None
        if self.pos_embed is not None:
            nn.init.trunc_normal_(self.pos_embed, std=0.02)
        self.blocks = nn.ModuleList(
            ViTBlock(dim, heads, mlp_hidden, grid, rel_bias=pos == "rel", max_dist=max_dist,
                     window=window) for _ in range(depth))
        self.norm = ChannelNorm(dim)
        self.unpatch = nn.Conv2d(dim, pix_dim * patch * patch, 1)
        self.decoder = nn.Sequential(circular_conv(pix_dim, decoder_hidden, 3), nn.GELU(),
                                     circular_conv(decoder_hidden, in_channels, 3))

    def tokens(self, frames, P):
        """frames (B, T, C, H, W), P (B, K, T, 2) -> patch tokens (B*K, T, D, H/p, W/p) of the
        slot frames: the frames are moved into each slot frame first, in pixels."""
        B, T, C, H, W = frames.shape
        K = P.shape[1]
        slot = torus_shift(frames[:, None].expand(B, K, T, C, H, W), -P)
        z = self.embed(slot.reshape(B * K * T, C, H, W))
        if self.pos_embed is not None:
            z = z + self.pos_embed
        return z.view(B * K, T, *z.shape[1:])

    def slot_features(self, y):
        """Slot output tokens (..., D, h, w) -> normalized pixel features (..., pix_dim, H, W):
        the final norm per token, a linear map to p x p pixels of pix_dim channels, and a pixel
        shuffle. The read-out (METransformer.read) moves these to the slot positions."""
        lead = y.shape[:-3]
        z = self.unpatch(self.norm(y).reshape(-1, *y.shape[-3:]))
        z = F.pixel_shuffle(z, self.patch)
        return z.view(*lead, *z.shape[1:])
