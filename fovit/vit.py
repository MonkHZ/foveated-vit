"""A small pre-norm ViT whose attention layers can be foveated.

No absolute position embedding: positions come from 2D RoPE inside attention,
so pooled cells can be placed at fractional (centroid) coordinates.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .attention import FoveatedAttention


class Mlp(nn.Sequential):
    def __init__(self, dim, ratio=4.0, drop=0.0):
        hidden = int(dim * ratio)
        super().__init__(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(drop),
                         nn.Linear(hidden, dim), nn.Dropout(drop))


class DropPath(nn.Module):
    def __init__(self, p=0.0):
        super().__init__()
        self.p = p

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        keep = x.new_empty(x.shape[0], *([1] * (x.ndim - 1))).bernoulli_(1 - self.p)
        return x * keep / (1 - self.p)


class Block(nn.Module):
    def __init__(self, dim, num_heads, attn_kwargs, mlp_ratio=4.0, drop_path=0.0):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = FoveatedAttention(dim, num_heads, **attn_kwargs)
        self.mlp = Mlp(dim, mlp_ratio)
        self.drop_path = DropPath(drop_path)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        return x + self.drop_path(self.mlp(self.norm2(x)))


class FoViT(nn.Module):
    """
    foveated_layers: indices of blocks that use foveated attention; the rest use
    full attention (num_levels=1). None means all blocks are foveated.
    local_only: foveated blocks keep only the full-resolution fovea (no pooled
    periphery). Control for whether the periphery helps.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 dim=192, depth=12, num_heads=3, mlp_ratio=4.0, drop_path=0.1,
                 num_levels=3, radii=(2.0, 5.0), foveated_layers=None,
                 size_bias=True, metric="euclidean", local_only=False):
        super().__init__()
        grid = img_size // patch_size
        self.patch_embed = nn.Conv2d(in_chans, dim, patch_size, patch_size)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        foveated = set(range(depth) if foveated_layers is None else foveated_layers)
        bad = sorted(i for i in foveated if not 0 <= i < depth)
        if bad:
            raise ValueError(f"foveated_layers {bad} out of range for depth {depth}")
        if num_levels == 1:
            foveated = set()                 # one level is full attention everywhere
        dpr = torch.linspace(0, drop_path, depth).tolist()
        blocks = []
        for i in range(depth):
            fov = i in foveated
            kw = dict(grid_size=grid, num_prefix_tokens=1, size_bias=size_bias, metric=metric,
                      num_levels=num_levels if fov else 1, radii=radii if fov else (),
                      local_only=local_only and fov)
            blocks.append(Block(dim, num_heads, kw, mlp_ratio, dpr[i]))
        self.blocks = nn.ModuleList(blocks)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, num_classes)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight); nn.init.zeros_(m.bias)

    def forward_features(self, x):
        x = self.patch_embed(x).flatten(2).transpose(1, 2)          # (B, N, C), row-major
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], 1)
        for blk in self.blocks:
            x = blk(x)
        return self.norm(x)

    def forward(self, x):
        return self.head(self.forward_features(x)[:, 0])


def fovit_tiny(**kw):
    return FoViT(dim=192, depth=12, num_heads=3, **kw)


def fovit_small(**kw):
    return FoViT(dim=384, depth=12, num_heads=6, **kw)
