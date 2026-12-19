"""First experiment: foveated vs full attention on CIFAR-100.

    python scripts/train_cifar.py --attn foveated --epochs 100
    python scripts/train_cifar.py --attn full     --epochs 100

32x32 images with 2x2 patches -> 16x16 token grid (256 tokens), small enough
to train on a laptop GPU / Apple MPS. Needs: torch, torchvision.

A checkpoint is written to <out>/<tag>.ckpt.pt after every epoch. Pass
--resume to continue from it after a crash (starts fresh if there is none).
--seed makes the init, data order and augmentation repeatable; GPU kernels
are not forced to be deterministic, so seeded runs can still differ slightly.
"""
import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from torchvision.transforms import v2

from fovit.vit import FoViT


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--attn", choices=["foveated", "full"], default="foveated")
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--radii", type=float, nargs="*", default=[2.0, 4.0, 8.0])
    p.add_argument("--no-size-bias", action="store_true")
    p.add_argument("--cls-view", choices=["coarse", "full"], default="coarse",
                   help="what CLS attends to in foveated layers: coarsest level only "
                        "(original) or every token at full resolution")
    p.add_argument("--local-layers", type=int, nargs="*", default=[],
                   help="foveated layers whose patch queries see only the fovea (no periphery)")
    p.add_argument("--fovea-heads", type=int, default=0,
                   help="separate channels: this many heads see only the fovea, the rest only "
                        "the periphery (0 = off)")
    p.add_argument("--falloff", choices=["hard", "soft"], default="hard",
                   help="hard quadtree rings, or learned soft per-head falloff (Phase 2)")
    p.add_argument("--pool", choices=["mean", "rope", "moment"], default="mean",
                   help="pooled cell keys: mean (average, then RoPE at centroid), rope (RoPE "
                        "each key, then average), moment (rope + variance correction)")
    p.add_argument("--stem", choices=["patch", "conv"], default="patch",
                   help="patch embedding: one 2x2 linear patch (ViT) or a small conv stem")
    p.add_argument("--mixup", type=float, default=0.0, help="Mixup alpha (0 = off)")
    p.add_argument("--cutmix", type=float, default=0.0,
                   help="CutMix alpha (0 = off); with --mixup, one of the two per batch")
    p.add_argument("--reprob", type=float, default=0.0, help="random erasing probability")
    p.add_argument("--amp", choices=["none", "bf16"], default="none",
                   help="bf16 autocast for speed (keep it the same within a comparison)")
    p.add_argument("--impl", choices=["dense", "sparse"], default="dense",
                   help="dense mask, or block-sparse gather (Phase 3; same result, hard only)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/<tag>.ckpt.pt if it exists")
    return p.parse_args()


# Args that must match for a checkpoint to be resumed.
RESUME_KEYS = ("attn", "levels", "radii", "no_size_bias", "cls_view", "local_layers", "fovea_heads",
               "falloff", "pool", "stem", "mixup", "cutmix", "reprob", "epochs", "bs", "lr", "wd", "seed")
# Values for args added after some checkpoints were written.
ARG_DEFAULTS = {"cls_view": "coarse", "local_layers": [], "fovea_heads": 0, "falloff": "hard",
                "impl": "dense", "pool": "mean",
                "stem": "patch", "mixup": 0.0, "cutmix": 0.0, "reprob": 0.0, "amp": "none"}


def make_model(a: dict) -> FoViT:
    """The CIFAR model for an args dict (vars(args) or a checkpoint's "args")."""
    a = {**ARG_DEFAULTS, **a}
    fov = a["attn"] == "foveated"
    return FoViT(img_size=32, patch_size=2, num_classes=100, dim=192, depth=9, num_heads=3,
                 drop_path=0.1, num_levels=a["levels"] if fov else 1,
                 radii=tuple(a["radii"]) if fov else (), size_bias=not a["no_size_bias"],
                 cls_view=a["cls_view"], local_layers=a["local_layers"] if fov else (),
                 fovea_heads=a["fovea_heads"] if fov else 0,
                 falloff=a["falloff"] if fov else "hard", impl=a["impl"] if fov else "dense",
                 pool=a["pool"] if fov else "mean", stem=a["stem"])


def run_tag(a: dict) -> str:
    """File name stem for a run; only non-default options add a suffix."""
    a = {**ARG_DEFAULTS, **a}
    if a["attn"] != "foveated":
        return "full" + recipe_tag(a)
    tag = f"foveated_L{a['levels']}_r{'-'.join(map(str, a['radii']))}"
    if a["cls_view"] == "full":
        tag += "_clsfull"
    if a["no_size_bias"]:
        tag += "_nobias"
    if a["local_layers"]:
        ll = sorted(a["local_layers"])
        contiguous = ll == list(range(ll[0], ll[-1] + 1))
        tag += f"_local{ll[0]}-{ll[-1]}" if contiguous else "_local" + ".".join(map(str, ll))
    if a["fovea_heads"]:
        tag += f"_split{a['fovea_heads']}"
    if a["falloff"] == "soft":
        tag += "_soft"
    if a["pool"] != "mean":
        tag += f"_pool{a['pool']}"
    return tag + recipe_tag(a)


def recipe_tag(a: dict) -> str:
    """Suffix for training-recipe options that differ from the original runs."""
    tag = "_convstem" if a["stem"] == "conv" else ""
    for k, short in (("mixup", "mx"), ("cutmix", "cm"), ("reprob", "re")):
        if a[k]:
            tag += f"_{short}{a[k]:g}"
    return tag


def rng_state():
    s = dict(py=random.getstate(), np=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["py"]); np.random.set_state(s["np"]); torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    a = get_args()
    dev = device()
    if a.seed is not None:
        random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    # Own generator for shuffling and worker seeds, so its state can be checkpointed.
    gen = torch.Generator()
    gen.manual_seed(a.seed if a.seed is not None else torch.seed())
    mean, std = (0.507, 0.487, 0.441), (0.267, 0.256, 0.276)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.TrivialAugmentWide(), T.ToTensor(), T.Normalize(mean, std)]
                         + ([T.RandomErasing(p=a.reprob)] if a.reprob else []))
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    train = torchvision.datasets.CIFAR100(a.data, True, train_tf, download=True)
    test = torchvision.datasets.CIFAR100(a.data, False, test_tf, download=True)
    tl = torch.utils.data.DataLoader(train, a.bs, shuffle=True, num_workers=a.workers, drop_last=True,
                                     generator=gen)
    vl = torch.utils.data.DataLoader(test, 256, num_workers=a.workers)

    model = make_model(vars(a)).to(dev)
    mixers = []                                 # batch-level Mixup / CutMix (soft targets)
    if a.mixup:
        mixers.append(v2.MixUp(alpha=a.mixup, num_classes=100))
    if a.cutmix:
        mixers.append(v2.CutMix(alpha=a.cutmix, num_classes=100))
    mix = None if not mixers else mixers[0] if len(mixers) == 1 else v2.RandomChoice(mixers)
    amp = torch.autocast(dev, dtype=torch.bfloat16, enabled=a.amp == "bf16")
    for i, blk in enumerate(model.blocks):     # print each distinct layer config once
        if i == 0 or repr(blk.attn) != repr(model.blocks[i - 1].attn):
            print(f"block {i}:", blk.attn)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}")

    # Soft-falloff radii/temperatures and the moment-pooling gain get no weight
    # decay (it would shrink them toward 0); every other parameter is decayed.
    falloff = [p for n, p in model.named_parameters() if "falloff_" in n or "moment_gain" in n]
    rest = [p for n, p in model.named_parameters() if "falloff_" not in n and "moment_gain" not in n]
    groups = [dict(params=rest)] + ([dict(params=falloff, weight_decay=0.0)] if falloff else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(tl), 5 * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / (steps - warm))))

    tag = run_tag(vars(a))
    os.makedirs(a.out, exist_ok=True)
    ckpt_path = os.path.join(a.out, f"{tag}.ckpt.pt")
    log, start = [], 0
    if a.resume and os.path.exists(ckpt_path):
        # Load on CPU: RNG states must be CPU tensors; load_state_dict moves weights to dev.
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = {**ARG_DEFAULTS, **ck["args"]}
        diff = {k: (saved.get(k), getattr(a, k)) for k in RESUME_KEYS
                if saved.get(k) != getattr(a, k)}
        if diff:
            sys.exit(f"checkpoint {ckpt_path} was made with different args (saved, now): {diff}")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); gen.set_state(ck["gen"]); set_rng_state(ck["rng"])
        log, start = ck["log"], ck["epoch"]
        print(f"resumed from {ckpt_path} at epoch {start}", flush=True)
    elif a.resume:
        print(f"no checkpoint at {ckpt_path}, starting fresh", flush=True)
    if start >= a.epochs:
        print("already finished", flush=True)
        return

    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            if mix is not None:
                x, y = mix(x, y)                 # y becomes (B, 100) class probabilities
            with amp:
                loss = F.cross_entropy(model(x).float(), y, label_smoothing=0.1)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); tot += loss.item()
        model.eval(); correct = 0
        with torch.no_grad():
            for x, y in vl:
                with amp:
                    correct += (model(x.to(dev)).argmax(1).cpu() == y).sum().item()
        acc = correct / len(test)
        rec = dict(epoch=ep + 1, loss=tot / len(tl), acc=acc, sec=time.time() - t0)
        if a.falloff == "soft":                  # learned level boundaries, mean over heads
            rec["radii"] = [[round(r, 3) for r in blk.attn.falloff_radii().mean(0).tolist()]
                            for blk in model.blocks if blk.attn.falloff == "soft"]
        if a.pool == "moment":                   # learned variance gain per layer and head
            rec["moment_gain"] = [[round(g, 3) for g in blk.attn.moment_gain.tolist()]
                                  for blk in model.blocks if hasattr(blk.attn, "moment_gain")]
        log.append(rec); print(rec, flush=True)
        with open(os.path.join(a.out, f"{tag}.json"), "w") as f:
            json.dump(dict(args=vars(a), log=log), f, indent=1)
        tmp = ckpt_path + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        gen=gen.get_state(), rng=rng_state(), log=log, epoch=ep + 1, args=vars(a)), tmp)
        os.replace(tmp, ckpt_path)  # atomic, so a crash mid-save keeps the old checkpoint


if __name__ == "__main__":
    main()
