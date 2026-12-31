"""Inference-only pilot on the prior-periphery checkpoints from imagenette_scale."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F

from fovit.attention import apply_rope
from scripts.imagenette_scale import Config, measure, network, sample, save, views


def choose_patches(grid, centers, count):
    """Nearest square window to each fixation. Translate at edges to preserve budget."""
    side = int(count**.5)
    if side**2 != count or not 0 < side <= grid:
        raise ValueError("Use a square, nonempty patch budget within the image")
    r = (centers // grid - side // 2).clamp(0, grid - side)
    c = (centers % grid - side // 2).clamp(0, grid - side)
    idx = torch.arange(count, device=centers.device)
    return (r * grid + c)[:, None] + (idx // side * grid + idx % side)[None]


def partial_block(block, x, patches, select=False):
    """CLS plus selected patch queries. Keep every patch available as a key and value."""
    a = block.attn
    g = a.geometry
    b, n, dim = x.shape
    heads, d = a.num_heads, a.head_dim
    batch = torch.arange(b, device=x.device)[:, None]
    rows = torch.cat([patches.new_zeros(b, 1), patches + 1], dim=1)
    normalized = block.norm1(x)
    w, bias = a.qkv.weight, a.qkv.bias
    q = F.linear(normalized[batch, rows], w[:dim], bias[:dim])
    q = q.reshape(b, -1, heads, d).transpose(1, 2)
    kv = F.linear(normalized, w[dim:], bias[dim:])
    k, v = kv.reshape(b, n, 2, heads, d).permute(2, 0, 3, 1, 4).unbind()
    # The final block only needs CLS, which can never read pooled cells here.
    if patches.size(1) and a.periphery and not a.full:
        coarse = torch.einsum("kn,bnd->bkd", a.pool[g.N:].to(kv.dtype), kv[:, 1:])
        ck, cv = coarse.reshape(b, -1, 2, heads, d).permute(2, 0, 3, 1, 4).unbind()
        k, v = torch.cat((k, ck), 2), torch.cat((v, cv), 2)
    if a.use_rope:
        length = k.size(2) - 1
        kt = apply_rope(k[:, :, 1:], a.k_cos[:length], a.k_sin[:length])
        k = torch.cat((k[:, :, :1], kt), 2)
        if patches.size(1):
            qt = apply_rope(q[:, :, 1:], a.q_cos[patches][:, None], a.q_sin[patches][:, None])
            q = torch.cat((q[:, :, :1], qt), 2)
    center = None
    if select:
        scores = q[:, :, :1] @ k[:, :, :n].transpose(-1, -2) / d**.5
        center = scores.float().softmax(-1).mean(1)[:, 0, 1:].argmax(-1)
    mask = None
    if patches.size(1) and not a.full:
        mask = a.attn_bias[rows, :k.size(2)][:, None].to(q.dtype)
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    h = x[batch, rows] + a.proj(y.transpose(1, 2).reshape(b, -1, dim))
    h = h + block.mlp(block.norm2(h))
    if not patches.size(1):
        return h, center
    result = x.clone()
    result[batch, rows] = h
    return result, center


class Fixation(torch.nn.Module):
    """After three dense blocks, move one window using the preceding CLS attention."""
    def __init__(self, model, mode="adaptive", start=3, side=None):
        super().__init__()
        self.model = model
        self.mode = mode
        self.start = start
        self.grid = model.blocks[0].attn.geometry.H
        self.side = self.grid // 2 if side is None else side
        if mode not in ("adaptive", "center", "cls_only"):
            raise ValueError("Expected adaptive, center or cls_only")
        if not 1 <= start < len(model.blocks)-1 or not 1 <= self.side <= self.grid:
            raise ValueError("Need a valid window and an intermediate starting block")
        for blk in model.blocks:
            a = blk.attn
            if (a.cls_view != "full" or a.falloff != "hard" or a.fovea_heads
                    or a.num_prefix_tokens != 1 or a.pool_mode != "mean"
                    or a.geometry.W != self.grid or a.geometry.H != self.grid or a.qkv.bias is None):
                raise ValueError("Expected square hard attention with global CLS and mean pooling")

    @torch.inference_mode()
    def forward(self, images):
        if self.training:
            raise RuntimeError("Call eval() before running fixation inference")
        model = self.model
        z = model.patch_embed(images).flatten(2).transpose(1, 2)
        b, n, _ = z.shape
        x = torch.cat([model.cls_token.expand(b, -1, -1), z], 1)
        ids = torch.arange(n, device=x.device).expand(b, n)
        anchor = ids.new_full((b,), (self.grid // 2) * (self.grid + 1))
        for i, block in enumerate(model.blocks):
            if i == len(model.blocks) - 1:
                x, _ = partial_block(block, x, ids[:, :0])
            elif self.mode == "cls_only" or i < self.start - 1:
                x = block(x)
            else:
                adaptive = self.mode == "adaptive"
                x, selected = partial_block(block, x, ids, select=adaptive and i < len(model.blocks)-2)
                if i < len(model.blocks)-2:
                    ids = choose_patches(self.grid, selected if adaptive else anchor, self.side**2)
        return model.head(model.norm(x[:, 0]))


def benchmark(result, root="data"):
    result = Path(result)
    payload = json.loads(result.read_text())
    cfg = Config(**payload["config"])
    val, labels, val_id = sample(root, "val", cfg.val_per_class, cfg.split_seed+1)
    if val_id != payload["val_id"] or torch.cuda.get_device_name() != payload["gpu"]:
        raise ValueError("The validation split or GPU differs from training")
    dtype = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}[payload["precision"]]
    target = result.with_name("fovit-fixation.json")
    rows = []
    for arm in payload["rows"]:
        if arm["variant"] != "prior":
            continue
        size = arm["size"]
        model = network(cfg, size, "prior")
        state = torch.load(result.parent / (arm["name"]+".pt"), map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        model.cuda().eval()
        x = views(val, size)
        for mode in ("dense", "cls_only", "center", "adaptive"):
            test = model if mode == "dense" else Fixation(model, mode).eval()
            s = measure(test, x, labels, cfg, dtype)
            speed = s["images_per_second"]
            if mode == "dense":
                reference = speed
            rows.append(dict(name=arm["name"], mode=mode, relative_speed=speed/reference, **s))
            print(f"{arm['name']} {mode} clean {s['clean']:.2f} degraded {s['degraded']:.2f} "
                  f"{speed:.0f} img/s ({speed/reference:.2f}x)", flush=True)
            save(target, dict(source=payload["source"], gpu=payload["gpu"], val_id=val_id, rows=rows))
    if not rows:
        raise ValueError("No completed prior checkpoint")
    return target
