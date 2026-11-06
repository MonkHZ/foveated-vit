"""First experiment: foveated vs full attention on CIFAR-100.

    python scripts/train_cifar.py --attn foveated --epochs 100
    python scripts/train_cifar.py --attn full     --epochs 100

32x32 images with 2x2 patches -> 16x16 token grid (256 tokens), small enough
to train on a laptop GPU / Apple MPS. Needs: torch, torchvision.
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

from fovit.vit import FoViT


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attn", choices=["foveated", "full"], default="foveated")
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--radii", type=float, nargs="*", default=[2.0, 4.0, 8.0])
    p.add_argument("--no-size-bias", action="store_true")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs")
    p.add_argument("--workers", type=int, default=4)
    return p.parse_args()


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    a = get_args()
    dev = device()
    mean, std = (0.507, 0.487, 0.441), (0.267, 0.256, 0.276)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.TrivialAugmentWide(), T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = torchvision.datasets.CIFAR100(a.data, True, train_tf, download=True)
    test = torchvision.datasets.CIFAR100(a.data, False, test_tf, download=True)
    tl = torch.utils.data.DataLoader(train, a.bs, shuffle=True, num_workers=a.workers, drop_last=True)
    vl = torch.utils.data.DataLoader(test, 256, num_workers=a.workers)

    fov = a.attn == "foveated"
    model = FoViT(img_size=32, patch_size=2, num_classes=100, dim=192, depth=9, num_heads=3,
                  drop_path=0.1, num_levels=a.levels if fov else 1,
                  radii=tuple(a.radii) if fov else (), size_bias=not a.no_size_bias).to(dev)
    print(model.blocks[0].attn)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}")

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(tl), 5 * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))

    tag = f"{a.attn}_L{a.levels}_r{'-'.join(map(str, a.radii))}" if fov else "full"
    os.makedirs(a.out, exist_ok=True)
    log = []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            loss = F.cross_entropy(model(x), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item()
        model.eval(); correct = 0
        with torch.no_grad():
            for x, y in vl:
                correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
        acc = correct / len(test)
        rec = dict(epoch=ep + 1, loss=tot / len(tl), acc=acc, sec=time.time() - t0)
        log.append(rec); print(rec, flush=True)
        with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
            json.dump(dict(args=vars(a), log=log), f, indent=1)


if __name__ == "__main__":
    main()
