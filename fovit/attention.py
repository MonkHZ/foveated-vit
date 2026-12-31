"""Foveated multi-head self-attention.

Every patch query attends to a pyramid of pooled keys/values chosen so that
the image is covered exactly once: full-resolution tokens near the query,
progressively coarser pooled cells farther out (see geometry.py).

Prefix tokens (CLS) are keys for everyone. What a CLS query sees is set by
cls_view: "coarse" (the original Phase 1 choice) gives it only the coarsest
level, e.g. 4 cells of 64 tokens for 4 levels on a 16x16 grid, which caps how
much the classifier can read; "full" gives it every token at full resolution.
"full" costs N keys for the single CLS query and, when the patch queries also
see everything at full resolution, makes the layer equal to full attention.

Variants of what patch queries see (all default to the original behaviour):

- periphery=False: only the fovea, i.e. the full-resolution (level-0) cells
  of the quadtree selection, plus CLS. A local-attention control.
- fovea_heads=f: separate channels. Heads 0..f-1 see only the fovea, the
  other heads only the pooled periphery, so the two compete in separate
  softmaxes and land in separate output channels.
- falloff="soft" (Phase 2): no hard quadtree. Every query sees every pyramid
  cell, weighted by a learned per-head partition of unity over levels as a
  function of the distance from the query to the cell centroid. The fovea is
  centred on the query instead of snapped to the 2^l grid. Dense, so it is
  for accuracy, not speed.
- impl="sparse" (Phase 3): same result as the dense hard path, computed by
  pooling the pyramid with hierarchical sum pooling (O(N)) and gathering, for
  each t x t tile of queries, only the union of the cells its queries use.
  Cost is O(N * keys per tile) instead of O(N * K) with K ~ 1.33 N.

num_levels=1 gives ordinary full attention with the same code path, which is
the baseline to compare against.
"""
from __future__ import annotations

import math
import numpy as np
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


def _inv_softplus(x: torch.Tensor) -> torch.Tensor:
    return x + torch.log(-torch.expm1(-x))


def pyramid_pool(x: torch.Tensor, H: int, W: int, num_levels: int) -> torch.Tensor:
    """(B, h, H*W, d) row-major tokens -> (B, h, K, d) pyramid in geometry order.

    Hierarchical sum pooling: each level sums 2x2 blocks of the level below
    (zero-padding ragged borders) and divides by the token count, so it equals
    geometry.pool @ x at O(N) cost instead of O(K * N).
    """
    B, h, N, d = x.shape
    s = x.transpose(-1, -2).reshape(B * h, d, H, W)
    c = x.new_ones(1, 1, H, W)
    out = [x]
    for _ in range(1, num_levels):
        pad = (0, s.shape[-1] % 2, 0, s.shape[-2] % 2)
        s = F.avg_pool2d(F.pad(s, pad), 2) * 4
        c = F.avg_pool2d(F.pad(c, pad), 2) * 4
        lvl = (s / c).reshape(B, h, d, -1).transpose(-1, -2)
        out.append(lvl)
    return torch.cat(out, 2)


class FoveatedAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int, grid_size, num_levels: int = 3,
                 radii=(2.0, 5.0), num_prefix_tokens: int = 1, qkv_bias: bool = True,
                 size_bias: bool = True, use_rope: bool = True, rope_theta: float = 100.0,
                 metric: str = "euclidean", attn_drop: float = 0.0, proj_drop: float = 0.0,
                 cls_view: str = "coarse", periphery: bool = True, fovea_heads: int = 0,
                 falloff: str = "hard", impl: str = "dense", tile: int = 4,
                 pool: str = "mean"):
        super().__init__()
        if dim % num_heads:
            raise ValueError("dim must be divisible by num_heads")
        if cls_view not in ("coarse", "full"):
            raise ValueError(f"cls_view must be 'coarse' or 'full', got {cls_view!r}")
        if falloff not in ("hard", "soft"):
            raise ValueError(f"falloff must be 'hard' or 'soft', got {falloff!r}")
        if pool not in ("mean", "rope", "moment"):
            raise ValueError(f"pool must be 'mean', 'rope' or 'moment', got {pool!r}")
        if impl not in ("dense", "sparse"):
            raise ValueError(f"impl must be 'dense' or 'sparse', got {impl!r}")
        if not 0 <= fovea_heads < num_heads:
            raise ValueError("fovea_heads must be in [0, num_heads)")
        self.full = num_levels == 1
        if self.full and (fovea_heads or not periphery or falloff != "hard"):
            raise ValueError("periphery/fovea_heads/falloff need num_levels > 1")
        if fovea_heads and not periphery:
            raise ValueError("fovea_heads needs the periphery (periphery=True)")
        if falloff == "soft" and (fovea_heads or not periphery or impl != "dense"):
            raise ValueError("falloff='soft' supports only the default dense, full-view layer")
        self.cls_view, self.periphery, self.fovea_heads = cls_view, periphery, fovea_heads
        self.falloff, self.impl = falloff, impl
        # How a pooled cell summarises its tokens' keys:
        #   mean:   average the keys, then rotate the average to the centroid.
        #   rope:   rotate each key at its own position, then average; the cell
        #           key is the exact mean of the logits q.k_j over the cell.
        #   moment: "rope" plus a variance correction. For keys ~ N(mu, S) in a
        #           cell, mean_j exp(q.k_j/sqrt(d)) ~ exp(q.mu/sqrt(d) + q'Sq/(2d)),
        #           so each cell adds q'Sq/(2d) (diagonal S, averaged over each
        #           rotary pair so it is rotation invariant), times a learned
        #           per-head gain. Implemented as extra q/k channels.
        self.pool_mode = "mean" if num_levels == 1 else pool
        H, W = (grid_size, grid_size) if isinstance(grid_size, int) else grid_size
        self.num_heads, self.head_dim = num_heads, dim // num_heads
        self.num_prefix_tokens = P = num_prefix_tokens
        self.use_rope, self.attn_drop, self.size_bias = use_rope, attn_drop, size_bias

        geo = build_geometry(H, W, num_levels, radii, metric)
        self.geometry = geo
        N, K = geo.N, geo.K

        # What each head's patch queries see: (h, N, K) bool, or (1, N, K) if shared.
        lvl0 = geo.key_level == 0
        fov, per = geo.mask & lvl0[None], geo.mask & ~lvl0[None]
        if not periphery:
            head_masks = fov[None]
        elif fovea_heads:
            head_masks = np.stack([fov] * fovea_heads + [per] * (num_heads - fovea_heads))
        else:
            head_masks = geo.mask[None]
        self._head_masks = head_masks
        hm = head_masks.shape[0]

        log_counts = torch.log(torch.from_numpy(geo.counts)).float()
        allowed = torch.zeros(hm, P + N, P + K, dtype=torch.bool)
        allowed[:, :, :P] = True
        cls_cells = geo.top_mask if cls_view == "coarse" else lvl0
        allowed[:, :P, P:] = torch.from_numpy(cls_cells)
        allowed[:, P:, P:] = torch.from_numpy(head_masks)
        bias = torch.zeros(hm, P + N, P + K)
        if size_bias:
            bias[:, :, P:] += log_counts
        bias = bias.masked_fill(~allowed, float("-inf"))
        if hm == 1:
            bias = bias[0]                       # (T, P+K), broadcast over heads
        self.register_buffer("pool", torch.from_numpy(geo.pool).float(), persistent=False)
        self.register_buffer("attn_bias", bias, persistent=False)

        if falloff == "soft":
            # Boundary between level l and l+1 at distance R_l from the query to
            # the cell centroid, R_l = cumsum(softplus(gap)); softness tau * 2^l.
            # Init near the hard rings: radii[l] plus half a level-(l+1) cell.
            init = torch.tensor([r + 2 ** l for l, r in enumerate(geo.radii)])
            gaps = torch.diff(init, prepend=torch.zeros(1))
            self.falloff_gap = nn.Parameter(_inv_softplus(gaps).repeat(num_heads, 1))
            self.falloff_temp = nn.Parameter(torch.full((num_heads,), float(_inv_softplus(torch.tensor(1.0)))))
            ty, tx = np.divmod(np.arange(N), W)
            tok = np.stack([ty, tx], 1).astype(np.float64)
            dist = np.sqrt(((tok[:, None] - geo.centroids[None]) ** 2).sum(-1))
            self.register_buffer("cell_dist", torch.from_numpy(dist).float(), persistent=False)
            self.register_buffer("log_counts", log_counts, persistent=False)

        if impl == "sparse" and not self.full:
            self._build_sparse(H, W, tile, log_counts)
        if self.pool_mode == "moment":
            self.moment_gain = nn.Parameter(torch.ones(num_heads))
            self.register_buffer("multi_cell", torch.from_numpy(geo.counts > 1).float()[:, None],
                                 persistent=False)

        if use_rope:
            tok = torch.stack(torch.meshgrid(torch.arange(H), torch.arange(W), indexing="ij"), -1)
            qc, qs = rope_2d_tables(tok.reshape(-1, 2).double(), self.head_dim, rope_theta)
            kc, ks = rope_2d_tables(torch.from_numpy(geo.centroids), self.head_dim, rope_theta)
            for name, t in dict(q_cos=qc, q_sin=qs, k_cos=kc, k_sin=ks).items():
                self.register_buffer(name, t, persistent=False)

        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    # ---------------------------------------------------------------- sparse
    def _build_sparse(self, H, W, t, log_counts):
        """Per t x t query tile: indices of the union of cells its queries use
        (over all heads), and the matching bias, padded to the largest tile."""
        if H % t or W % t:
            raise ValueError(f"impl='sparse' needs the grid ({H}x{W}) divisible by tile={t}")
        geo, P, K = self.geometry, self.num_prefix_tokens, self.geometry.K
        hm = self._head_masks                                     # (hm, N, K)
        ti, tj = H // t, W // t
        r, c = np.meshgrid(np.arange(t), np.arange(t), indexing="ij")
        perm = np.concatenate([((a * t + r) * W + (b * t + c)).ravel()
                               for a in range(ti) for b in range(tj)])   # tile-major order
        tiles = perm.reshape(ti * tj, t * t)
        unions = [np.flatnonzero(hm[:, q].any((0, 1))) for q in tiles]
        ku = max(len(u) for u in unions)
        ku += -(P + ku) % 8                                       # aligned key length
        idx = np.full((len(tiles), P + ku), P + K)                # pad -> zero key
        bias = torch.full((hm.shape[0], len(tiles), t * t, P + ku), float("-inf"))
        bias[..., :P] = 0.0
        for i, (q, u) in enumerate(zip(tiles, unions)):
            idx[i, :P] = np.arange(P)
            idx[i, P:P + len(u)] = P + u
            m = torch.from_numpy(hm[:, q][:, :, u])               # (hm, t*t, |u|)
            b = log_counts[u].expand_as(m) if self.size_bias else torch.zeros(m.shape)
            bias[:, i, :, P:P + len(u)] = b.masked_fill(~m, float("-inf"))
        self.tile_keys = P + ku
        self.register_buffer("tile_idx", torch.from_numpy(idx), persistent=False)
        self.register_buffer("tile_bias", bias, persistent=False)
        self.register_buffer("tile_perm", torch.from_numpy(perm), persistent=False)
        self.register_buffer("tile_inv", torch.from_numpy(np.argsort(perm)), persistent=False)
        cls_bias = self.attn_bias[..., :P, :]                     # CLS rows, dense keys
        self.register_buffer("cls_bias", cls_bias.clone(), persistent=False)

    # ------------------------------------------------------------------ soft
    def soft_falloff_bias(self) -> torch.Tensor:
        """(h, N, K) log level-weight (+ log count) for every query and cell."""
        geo = self.geometry
        L = geo.num_levels
        R = F.softplus(self.falloff_gap).cumsum(-1)                       # (h, L-1)
        tau = F.softplus(self.falloff_temp)[:, None] * 2.0 ** torch.arange(
            L - 1, device=R.device)                                       # (h, L-1)
        offs = list(geo.level_offsets) + [geo.K]
        out = []
        for l in range(L):
            d = self.cell_dist[:, offs[l]:offs[l + 1]]                    # (N, K_l)
            z = lambda j: (d - R[:, j, None, None]) / tau[:, j, None, None]
            if l == 0:
                lw = F.logsigmoid(-z(0))
            elif l == L - 1:
                lw = F.logsigmoid(z(l - 1))
            else:
                lw = (torch.sigmoid(z(l - 1)) - torch.sigmoid(z(l))).clamp_min(1e-6).log()
            out.append(lw)
        lw = torch.cat(out, -1)
        return lw + self.log_counts if self.size_bias else lw

    def falloff_radii(self) -> torch.Tensor:
        """Learned level boundaries (h, L-1), in tokens; soft falloff only."""
        return F.softplus(self.falloff_gap).cumsum(-1)

    # ---------------------------------------------------------------------
    def extra_repr(self) -> str:
        g = self.geometry
        keys = (f"all {g.K} cells" if self.falloff == "soft"
                else f"{self._head_masks.any(0).sum(1).mean():.1f}")
        s = f"grid={g.H}x{g.W}, levels={g.num_levels}, radii={g.radii}, keys/query={keys} of {g.N}"
        if self.full:
            return s
        s += f", cls_view={self.cls_view}"
        if not self.periphery:
            s += ", fovea only"
        if self.fovea_heads:
            s += f", fovea_heads={self.fovea_heads}/{self.num_heads}"
        if self.falloff == "soft":
            s += ", falloff=soft"
        if self.pool_mode != "mean":
            s += f", pool={self.pool_mode}"
        if self.impl == "sparse":
            s += f", impl=sparse (tile keys {self.tile_keys})"
        return s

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
        sparse = self.impl == "sparse" and not self.full
        mode = self.pool_mode
        rot_first = self.use_rope and mode != "mean" and not self.full
        if rot_first:                           # rotate keys at their own positions
            k_tok = apply_rope(k_tok, self.q_cos, self.q_sin)
        var = None
        # With a global CLS and local-only patches, no query uses pooled cells.
        local_only = (not self.periphery and self.cls_view == "full"
                      and not sparse and mode != "moment")
        if self.full or local_only:
            k_pyr, v_pyr = k_tok, v_tok
        else:
            if sparse:
                g = self.geometry
                pool = lambda t: pyramid_pool(t, g.H, g.W, g.num_levels)
            else:
                # The first N rows of pool are the identity at every grid size.
                pm = self.pool[self.geometry.N:].to(k.dtype)
                pool = lambda t: torch.cat([t, torch.einsum("kn,bhnd->bhkd", pm, t)], 2)
            k_pyr, v_pyr = pool(k_tok), pool(v_tok)
            if mode == "moment":                # E[k^2] - E[k]^2 cancels badly in bf16: use fp32
                with torch.autocast(k.device.type, enabled=False):
                    kf = k_tok.float() if k_tok.dtype in (torch.float16, torch.bfloat16) else k_tok
                    g = self.geometry
                    if sparse:
                        fpool = lambda t: pyramid_pool(t, g.H, g.W, g.num_levels)
                    else:
                        pf = self.pool.to(kf.dtype)
                        fpool = lambda t: torch.einsum("kn,bhnd->bhkd", pf, t)
                    mf, sf = fpool(kf), fpool(kf * kf)
                    var = (sf - mf * mf).clamp_min(0)
                    var = var.unflatten(-1, (-1, 2)).mean(-1) * self.multi_cell   # (B, h, K, d/2)
                var = var.to(k_pyr.dtype)

        q_pre, q_tok = q[:, :, :P], q[:, :, P:]
        if self.use_rope:                       # coarse cells sit at their centroids
            q_tok = apply_rope(q_tok, self.q_cos, self.q_sin)
            if not rot_first:
                k_pyr = apply_rope(k_pyr, self.k_cos[:k_pyr.size(2)], self.k_sin[:k_pyr.size(2)])

        k = torch.cat([k_pre, k_pyr], 2)
        v = torch.cat([v_pre, v_pyr], 2)
        scale = None
        if var is not None:                     # extra channels: q pair norms . gain * var
            d = self.head_dim
            sq = lambda t: t.unflatten(-1, (-1, 2)).pow(2).sum(-1)
            q_pre, q_tok = torch.cat([q_pre, sq(q_pre)], -1), torch.cat([q_tok, sq(q_tok)], -1)
            kv = var * (self.moment_gain.view(1, -1, 1, 1) / (2 * d ** 0.5))
            k = torch.cat([k, torch.cat([kv.new_zeros(B, self.num_heads, P, d // 2), kv], 2)], -1)
            scale = d ** -0.5
        drop = self.attn_drop if self.training else 0.0
        if sparse:
            out = self._sparse_attention(q_pre, q_tok, k, v, drop, scale)
        else:
            # An all-zero mask can disable the fast unmasked SDPA kernels.
            mask = None if self.full else self.attn_bias[..., :k.size(2)].to(q.dtype)
            if self.falloff == "soft":
                patch = torch.cat([mask.new_zeros(self.num_heads, self.geometry.N, P),
                                   self.soft_falloff_bias().to(q.dtype)], -1)
                mask = torch.cat([mask[:P].expand(self.num_heads, -1, -1), patch], 1)
            q = torch.cat([q_pre, q_tok], 2)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=drop, scale=scale)
        return self.proj_drop(self.proj(out.transpose(1, 2).reshape(B, T, C)))

    def _sparse_attention(self, q_pre, q_tok, k, v, drop, scale=None):
        B, h, N, dq = q_tok.shape                                 # dq > d with moment pooling
        d = v.shape[-1]
        out_pre = F.scaled_dot_product_attention(q_pre, k, v, attn_mask=self.cls_bias.to(q_tok.dtype),
                                                 dropout_p=drop, scale=scale)
        k = torch.cat([k, k.new_zeros(B, h, 1, dq)], 2)[:, :, self.tile_idx]   # (B, h, nt, S, dq)
        v = torch.cat([v, v.new_zeros(B, h, 1, d)], 2)[:, :, self.tile_idx]
        nt, S = self.tile_idx.shape
        qt = q_tok[:, :, self.tile_perm].reshape(B, h * nt, -1, dq)
        bias = self.tile_bias.to(q_tok.dtype).expand(h, -1, -1, -1).reshape(h * nt, -1, S)
        o = F.scaled_dot_product_attention(qt, k.reshape(B, h * nt, S, dq), v.reshape(B, h * nt, S, d),
                                           attn_mask=bias, dropout_p=drop, scale=scale)
        o = o.reshape(B, h, N, d)[:, :, self.tile_inv]
        return torch.cat([out_pre, o], 2)
