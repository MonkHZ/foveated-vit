"""A small pre-norm ViT whose attention layers can be foveated.

No absolute position embedding: positions come from 2D RoPE inside attention,
so pooled cells can be placed at fractional (centroid) coordinates.
"""
from __future__ import annotations

import math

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
    cls_view: what the CLS query sees in foveated blocks, "coarse" (coarsest
    level only) or "full" (all tokens); see fovit/attention.py.
    local_layers: foveated blocks whose patch queries see only the fovea (no
    periphery), e.g. range(6, 9) for "periphery early, fovea only late".
    fovea_heads, falloff, impl, tile: passed to every foveated block; see
    FoveatedAttention. Full-attention blocks ignore them.
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 dim=192, depth=12, num_heads=3, mlp_ratio=4.0, drop_path=0.1,
                 num_levels=3, radii=(2.0, 5.0), foveated_layers=None,
                 size_bias=True, metric="euclidean", cls_view="coarse", local_layers=(),
                 fovea_heads=0, falloff="hard", impl="dense", tile=4, pool="mean",
                 stem="patch"):
        super().__init__()
        grid = img_size // patch_size
        if stem == "patch":                 # plain ViT: one linear map per patch
            self.patch_embed = nn.Conv2d(in_chans, dim, patch_size, patch_size)
        elif stem == "conv":                # small conv stem (Xiao et al. 2021, "Early
            # convolutions help transformers see better"): a 3x3 conv at full
            # resolution, then one stride-2 3x3 conv per halving down to the patch grid.
            n = int(math.log2(patch_size))
            if 2 ** n != patch_size or n < 1:
                raise ValueError("stem='conv' needs patch_size to be a power of 2 (>= 2)")
            c, layers = dim // 2, []
            layers += [nn.Conv2d(in_chans, c, 3, 1, 1, bias=False), nn.BatchNorm2d(c), nn.GELU()]
            for i in range(n):
                out = dim if i == n - 1 else c
                layers.append(nn.Conv2d(c, out, 3, 2, 1, bias=i == n - 1))
                if i < n - 1:
                    layers += [nn.BatchNorm2d(c), nn.GELU()]
            self.patch_embed = nn.Sequential(*layers)
        else:
            raise ValueError(f"stem must be 'patch' or 'conv', got {stem!r}")
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        foveated = set(range(depth) if foveated_layers is None else foveated_layers)
        local = set(local_layers)
        if not local <= foveated:
            raise ValueError(f"local_layers {sorted(local - foveated)} are not foveated layers")
        dpr = torch.linspace(0, drop_path, depth).tolist()
        blocks = []
        for i in range(depth):
            fov = i in foveated
            kw = dict(grid_size=grid, num_prefix_tokens=1, size_bias=size_bias, metric=metric,
                      num_levels=num_levels if fov else 1, radii=radii if fov else (),
                      cls_view=cls_view)
            if fov:
                kw.update(periphery=i not in local, fovea_heads=0 if i in local else fovea_heads,
                          falloff="hard" if i in local else falloff, impl=impl, tile=tile,
                          pool=pool)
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
