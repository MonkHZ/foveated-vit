"""Phase 3 speed check: one attention layer, forward + backward, by grid size.

    python scripts/bench_attention.py
    python scripts/bench_attention.py --grids 16 32 64 --dtype bf16

Compares full attention (PyTorch SDPA), the dense-mask foveated layer and the
block-sparse foveated layer (impl="sparse") at the same total token count
per batch. Foveated uses radii 2, 4, 8, ... (one more level per doubling of
the grid), full-resolution CLS. Results go to runs/bench_attention.json.
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from fovit.attention import FoveatedAttention


def bench(layer, x, iters):
    def step():
        layer.zero_grad(set_to_none=True)
        layer(x).sum().backward()
    for _ in range(3):
        step()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        step()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters, torch.cuda.max_memory_allocated() / 2 ** 20


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--grids", type=int, nargs="+", default=[16, 32, 64])
    p.add_argument("--tokens", type=int, default=32768, help="batch size x tokens per image")
    p.add_argument("--dim", type=int, default=192)
    p.add_argument("--heads", type=int, default=3)
    p.add_argument("--tiles", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--dtype", choices=["fp32", "bf16"], default="fp32")
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--out", default="runs/bench_attention.json")
    a = p.parse_args()
    dev, dt = "cuda", dict(fp32=torch.float32, bf16=torch.bfloat16)[a.dtype]

    rows = []
    for G in a.grids:
        L = int(math.log2(G))                         # 16 -> 4 levels, radii 2, 4, 8 (as trained)
        radii = tuple(2.0 * 2 ** i for i in range(L - 1))
        B = max(1, a.tokens // (G * G))
        x = torch.randn(B, 1 + G * G, a.dim, device=dev, dtype=dt, requires_grad=True)
        layers = {"full": FoveatedAttention(a.dim, a.heads, G, num_levels=1, radii=())}
        kw = dict(num_levels=L, radii=radii, cls_view="full")
        if G <= 64:                                   # dense mask is (N, K): too big past 64x64
            layers["foveated dense"] = FoveatedAttention(a.dim, a.heads, G, **kw)
        for t in a.tiles:
            if G % t == 0 and G // t >= 2:
                layers[f"foveated sparse t{t}"] = FoveatedAttention(a.dim, a.heads, G, impl="sparse",
                                                                    tile=t, **kw)
        for name, layer in layers.items():
            layer = layer.to(dev, dt)
            try:
                ms, mb = bench(layer, x, a.iters)
            except torch.cuda.OutOfMemoryError:
                ms = mb = float("nan")
            torch.cuda.empty_cache()
            keys = (layer.tile_keys if "sparse" in name else
                    layer.geometry.keys_per_query().mean() if "dense" in name else G * G)
            rows.append(dict(grid=G, batch=B, levels=L, impl=name, ms=ms, mem_mb=mb,
                             keys=float(keys)))
            print(f"{G:3d}x{G:<3d} B={B:4d} {name:20s} {ms:8.2f} ms {mb:8.0f} MB  keys {keys:.0f}",
                  flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(args=vars(a), results=rows), f, indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
