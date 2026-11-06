"""Foveation geometry: which pyramid cells each query token attends to.

Everything here is NumPy and depends only on the grid size and config, so it is
computed once per (H, W, levels, radii) and cached as buffers in the model.

Pyramid
-------
Level l pools the H x W token grid into blocks of s = 2**l tokens per side
(ceil at the borders, averaging only the valid tokens). Cells nest: cell (a, b)
at level l is the parent of cells (2a..2a+1, 2b..2b+1) at level l-1.

Per-query selection (quadtree refinement)
-----------------------------------------
For a query token q, start from every cell of the coarsest level. A cell at
level l > 0 is *refined* (replaced by its 4 children) if its distance to q is
< radii[l-1]. The selected cells are the leaves of this refinement, so they
partition the image exactly once: fine near q, coarse far away.

Vectorised: cell c at level l is selected iff
    (l == top  or  dist(q, parent(c)) <  radii[l])      # parent was refined
and (l == 0    or  dist(q, c)         >= radii[l-1])    # c itself is not
With nondecreasing radii and dist = distance from q to the cell's box, a
refined cell's ancestors are always refined too, so this equals the recursion.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np


@dataclass
class FoveaGeometry:
    H: int
    W: int
    num_levels: int
    radii: tuple
    level_shapes: list          # [(h_l, w_l)] per level
    level_offsets: list         # start index of each level in the flat key axis
    pool: np.ndarray            # (K, N) averaging weights, rows sum to 1
    member: np.ndarray          # (K, N) bool, token n lies inside cell k
    counts: np.ndarray          # (K,) tokens per cell
    centroids: np.ndarray       # (K, 2) (row, col) of the cell centre in token units
    key_level: np.ndarray       # (K,) level of each cell
    mask: np.ndarray            # (N, K) bool, query n attends to cell k
    top_mask: np.ndarray        # (K,) bool, cells of the coarsest level

    @property
    def N(self) -> int:
        return self.H * self.W

    @property
    def K(self) -> int:
        return self.pool.shape[0]

    def keys_per_query(self) -> np.ndarray:
        return self.mask.sum(1)


def _box_distance(qy, qx, y0, y1, x0, x1, metric):
    """Distance from query centres (Nq,) to cell boxes (Nc,) -> (Nq, Nc).

    Boxes are given in token-centre coordinates [y0, y1] x [x0, x1] (inclusive),
    so a query inside the box has distance 0.
    """
    dy = np.maximum(np.maximum(y0[None] - qy[:, None], qy[:, None] - y1[None]), 0.0)
    dx = np.maximum(np.maximum(x0[None] - qx[:, None], qx[:, None] - x1[None]), 0.0)
    if metric == "euclidean":
        return np.sqrt(dy ** 2 + dx ** 2)
    if metric == "chebyshev":
        return np.maximum(dy, dx)
    raise ValueError(f"unknown metric {metric!r}")


def build_geometry(H: int, W: int, num_levels: int = 3, radii=(2.0, 5.0),
                   metric: str = "euclidean") -> FoveaGeometry:
    radii = tuple(float(r) for r in radii)
    if num_levels < 1:
        raise ValueError("num_levels must be >= 1")
    if len(radii) != num_levels - 1:
        raise ValueError(f"need {num_levels - 1} radii for {num_levels} levels, got {len(radii)}")
    if any(b < a for a, b in zip(radii, radii[1:])):
        raise ValueError("radii must be nondecreasing (fovea inside para-fovea inside periphery)")
    if radii and radii[0] <= 0:
        raise ValueError("radii[0] must be > 0 so each query sees its own token at full resolution")

    N = H * W
    ty, tx = np.divmod(np.arange(N), W)                    # token centres
    ty = ty.astype(np.float64); tx = tx.astype(np.float64)

    level_shapes, level_offsets = [], []
    boxes, member_rows, key_level, cell_ab = [], [], [], []
    off = 0
    for l in range(num_levels):
        s = 2 ** l
        h, w = math.ceil(H / s), math.ceil(W / s)
        level_shapes.append((h, w)); level_offsets.append(off)
        for a in range(h):
            for b in range(w):
                y0, y1 = a * s, min((a + 1) * s, H) - 1
                x0, x1 = b * s, min((b + 1) * s, W) - 1
                boxes.append((y0, y1, x0, x1))
                member_rows.append((ty >= y0) & (ty <= y1) & (tx >= x0) & (tx <= x1))
                key_level.append(l); cell_ab.append((a, b))
        off += h * w

    boxes = np.asarray(boxes, dtype=np.float64)
    member = np.stack(member_rows)                          # (K, N)
    counts = member.sum(1).astype(np.float64)
    pool = member / counts[:, None]
    centroids = np.stack([pool @ ty, pool @ tx], axis=1)
    key_level = np.asarray(key_level)
    K = len(key_level)

    y0, y1, x0, x1 = boxes.T
    dist_self = _box_distance(ty, tx, y0, y1, x0, x1, metric)   # (N, K)

    # parent index of every cell (−1 for the top level)
    parent = np.full(K, -1)
    for k in range(K):
        l = key_level[k]
        if l < num_levels - 1:
            a, b = cell_ab[k]
            _, pw = level_shapes[l + 1]
            parent[k] = level_offsets[l + 1] + (a // 2) * pw + (b // 2)

    mask = np.zeros((N, K), dtype=bool)
    for k in range(K):
        l = key_level[k]
        ok = np.ones(N, dtype=bool)
        if l < num_levels - 1:
            ok &= dist_self[:, parent[k]] < radii[l]      # parent refined (threshold of level l+1)
        if l > 0:
            ok &= dist_self[:, k] >= radii[l - 1]         # self not refined
        mask[:, k] = ok

    return FoveaGeometry(H=H, W=W, num_levels=num_levels, radii=radii,
                         level_shapes=level_shapes, level_offsets=level_offsets,
                         pool=pool, member=member, counts=counts, centroids=centroids,
                         key_level=key_level, mask=mask,
                         top_mask=key_level == num_levels - 1)
