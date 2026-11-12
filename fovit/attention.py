"""Foveated multi-head self-attention (Phase 1: hard rings).

Every patch query attends to a pyramid of pooled keys/values chosen so that
the image is covered exactly once: full-resolution tokens near the query,
progressively coarser pooled cells farther out (see geometry.py).

Prefix tokens (CLS) are keys for everyone; a CLS query sees the coarsest level.

num_levels=1 gives ordinary full attention with the same code path, which is
the baseline to compare against.

local_only=True is the control for the periphery: each patch query keeps the
same full-resolution fovea but drops the pooled cells, so it sees nothing
outside the fovea. CLS then attends to every token at full resolution, so the
model still has one global path.
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .geometry import build_geometry


def rope_2d_tables(pos: torch.Tensor, head_dim: int, theta: float = 100.0):
    """pos: (L, 2) row/col coordinates (may be fractional, e.g. cell centroids).
    Returns cos, sin of shape (L, head_dim // 2): first half of the rotary pairs
    encode the row, second half the column."""
    if head_dim % 4:
        raise ValueError("head_dim must be divisible by 4 for 2D RoPE")
    n = head_dim // 4                                         # pairs per axis
    freqs = theta ** (-torch.arange(n, dtype=torch.float64) / n)
    ang = torch.cat([pos[:, :1] * freqs, pos[:, 1:] * freqs], dim=1)   # (L, head_dim/2)
    return ang.cos().float(), ang.sin().float()


def apply_rope(t: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
    """t: (..., L, d); rotate consecutive pairs (t0, t1) by the table angles."""
    t0, t1 = t.float().unflatten(-1, (-1, 2)).unbind(-1)
    out = torch.stack([t0 * cos - t1 * sin, t0 * sin + t1 * cos], dim=-1)
    return out.flatten(-2).type_as(t)


class FoveatedAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, grid_size, num_levels: int = 3,
                 radii=(2.0, 5.0), num_prefix_tokens: int = 1, qkv_bias: bool = True,
                 size_bias: bool = True, use_rope: bool = True, rope_theta: float = 100.0,
                 metric: str = "euclidean", local_only: bool = False,
                 attn_drop: float = 0.0, proj_drop: float = 0.0):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        H, W = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.num_prefix_tokens = P = num_prefix_tokens
        self.use_rope, self.attn_drop = use_rope, attn_drop
        self.full = num_levels == 1
        self.local_only = local_only
        if local_only and num_levels == 1:
            raise ValueError("local_only needs num_levels > 1 (the fovea is defined by radii)")

        geo = build_geometry(H, W, num_levels, radii, metric)
        self.geometry = geo
        N, K = geo.N, geo.K

        allowed = torch.zeros(P + N, P + K, dtype=torch.bool)
        allowed[:, :P] = True
        allowed[:P, P:] = torch.from_numpy(geo.top_mask)
        allowed[P:, P:] = torch.from_numpy(geo.mask)
        if local_only:                          # drop the periphery: full-res cells only
            fine = torch.from_numpy(geo.key_level == 0)
            allowed[P:, P:] &= fine
            allowed[:P, P:] = fine
        bias = torch.zeros(P + N, P + K)
        if size_bias:
            bias[:, P:] += torch.log(torch.from_numpy(geo.counts)).float()
        bias = bias.masked_fill(~allowed, float("-inf"))

        self.register_buffer("pool", torch.from_numpy(geo.pool).float(), persistent=False)
        self.register_buffer("attn_bias", bias, persistent=False)
        if use_rope:
            tok = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij"), -1)
            qc, qs = rope_2d_tables(tok.reshape(-1, 2).double(), self.head_dim, rope_theta)
            kc, ks = rope_2d_tables(torch.from_numpy(geo.centroids), self.head_dim, rope_theta)
            for name, t in dict(q_cos=qc, q_sin=qs, k_cos=kc, k_sin=ks).items():
                self.register_buffer(name, t, persistent=False)

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def extra_repr(self) -> str:
        g = self.geometry
        return (f"grid={g.H}x{g.W}, levels={g.num_levels}, radii={g.radii}, "
                f"local_only={self.local_only}, "
                f"keys/query={self.keys_per_query().mean():.1f} of {g.N}")

    def keys_per_query(self):
        """Patch keys each patch query attends to (excluding prefix tokens)."""
        g = self.geometry
        if self.local_only:
            return g.mask[:, g.key_level == 0].sum(1)
        return g.keys_per_query()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        P = self.num_prefix_tokens
        if T != P + self.geometry.N:
            raise ValueError(f"expected {P + self.geometry.N} tokens, got {T}")

        q, k, v = (self.qkv(x).reshape(B, T, 3, self.num_heads, self.head_dim)
                   .permute(2, 0, 3, 1, 4).unbind(0))            # each (B, h, T, d)

        # Pool keys/values into the pyramid. Pooling after the linear projection
        # equals pooling the inputs first (averaging commutes with affine maps).
        k_pre, k_tok = k[:, :, :P], k[:, :, P:]
        v_pre, v_tok = v[:, :, :P], v[:, :, P:]
        if self.full:
            k_pyr, v_pyr = k_tok, v_tok
        else:
            pool = self.pool.to(k.dtype)
            k_pyr = torch.einsum("kn,bhnd->bhkd", pool, k_tok)
            v_pyr = torch.einsum("kn,bhnd->bhkd", pool, v_tok)

        q_pre, q_tok = q[:, :, :P], q[:, :, P:]
        if self.use_rope:                       # coarse cells sit at their centroids
            q_tok = apply_rope(q_tok, self.q_cos, self.q_sin)
            k_pyr = apply_rope(k_pyr, self.k_cos, self.k_sin)

        q = torch.cat([q_pre, q_tok], 2)
        k = torch.cat([k_pre, k_pyr], 2)
        v = torch.cat([v_pre, v_pyr], 2)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=self.attn_bias.to(q.dtype),
            dropout_p=self.attn_drop if self.training else 0.0)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, T, C)))
