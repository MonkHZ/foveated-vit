"""Straight-through window selection for FoViT. The teacher signal is classification."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F


class WindowPolicy(nn.Module):
    """Choose a square covering 1/4 of the patches, using previous CLS and image features."""
    def __init__(self, dim, grid, hidden=32):
        super().__init__()
        if grid < 4 or grid % 4:
            raise ValueError("Expected a square grid divisible by four")
        side = grid // 2
        index = torch.arange(grid**2).reshape(grid, grid)
        step = max(1, side // 4)
        windows = index.unfold(0, side, step).unfold(1, side, step).reshape(-1, side**2)
        masks = torch.zeros(len(windows), grid**2).scatter_(1, windows, 1.)
        self.register_buffer("windows", windows, persistent=False)
        self.register_buffer("masks", masks, persistent=False)
        self.norm = nn.LayerNorm(dim)
        self.query = nn.Linear(dim, hidden)
        self.key = nn.Linear(dim, hidden, bias=False)
        self.scale = math.sqrt(hidden)

    def forward(self, x, temperature=1., explore=True):
        h = self.norm(x)
        q = self.query(h[:, :1])
        k = self.key(h[:, 1:])
        # Score every candidate using the mean of its patch scores.
        pixel = (q @ k.transpose(1, 2)).squeeze(1) / self.scale
        logits = F.linear(pixel, self.masks.to(pixel.dtype)).float() / self.windows.size(1)
        if self.training and explore:
            # Use Gumbel noise while exploring. Use hard choices in both forward paths.
            logits = logits - torch.empty_like(logits).exponential_().clamp_min(1e-8).log()
        choice = logits.argmax(-1)
        if not self.training:
            return choice, self.masks[choice]
        # The soft surrogate routes classification gradients to all overlapping windows.
        with torch.autocast(x.device.type, enabled=False):
            soft = (logits / temperature).softmax(-1) @ self.masks.float()
        return choice, self.masks[choice] + (soft - soft.detach())


class AdaptiveFoViT(nn.Module):
    """Train with binary residual gates, then compute just the chosen queries in eval."""
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        first = backbone.blocks[0].attn
        grid = first.geometry.H
        if len(backbone.blocks) != 9:
            raise ValueError("The study uses nine blocks")
        for block in backbone.blocks:
            a = block.attn
            if (a.geometry.W != grid or a.geometry.H != grid or a.cls_view != "full"
                    or a.num_prefix_tokens != 1 or a.falloff != "hard" or a.pool_mode != "mean"
                    or a.fovea_heads or a.qkv.bias is None):
                raise ValueError("Need hard attention with one global CLS and mean pooling")
        self.policies = nn.ModuleList(WindowPolicy(first.qkv.in_features, grid) for _ in range(5))
        self.temperature = 1.
        self.explore = True

    def forward(self, images, *, dense_reference=False, return_choices=False):
        from scripts.imagenette_fixation import partial_block
        m = self.backbone
        z = m.patch_embed(images).flatten(2).transpose(1, 2)
        x = torch.cat((m.cls_token.expand(len(z), -1, -1), z), dim=1)
        choices = []
        for i, block in enumerate(m.blocks):
            if i < 3:
                x = block(x)
            elif i < 8:
                policy = self.policies[i - 3]
                index, gate = policy(x, self.temperature, self.explore)
                choices.append(index)
                if self.training or dense_reference:
                    h = block(x)
                    patches = x[:, 1:] + gate[..., None] * (h[:, 1:] - x[:, 1:])
                    x = torch.cat((h[:, :1], patches), dim=1)
                else:
                    x, _ = partial_block(block, x, policy.windows[index])
            elif self.training or dense_reference:
                x = block(x)
            else:
                empty = torch.empty(len(z), 0, device=x.device, dtype=torch.long)
                x, _ = partial_block(block, x, empty)
        y = m.head(m.norm(x[:, 0]))
        return (y, torch.stack(choices, 1)) if return_choices else y
