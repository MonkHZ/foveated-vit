"""First experiment: foveated vs full attention on CIFAR-100.

    python scripts/train_cifar.py --attn foveated --epochs 100
    python scripts/train_cifar.py --attn full     --epochs 100
    python scripts/train_cifar.py --attn local    --epochs 100   # fovea only, no periphery

32x32 images with 2x2 patches -> 16x16 token grid (256 tokens), small enough
to train on a laptop GPU / Apple MPS. Needs: torch, torchvision.

Each run writes <out>/<tag>.json (args + per-epoch log, "done": true when
finished) and <out>/<tag>.pt (checkpoint, overwritten every epoch). Rerun the
same command with --resume to continue a crashed run from its last epoch.
"""
import argparse
import json
import math
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T

from fovit.vit import FoViT

DEPTH = 9


def get_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--attn", choices=["foveated", "full", "local"], default="foveated",
                   help="local: foveated layers keep only the full-res fovea (no periphery)")
    p.add_argument("--levels", type=int, default=4)
    p.add_argument("--radii", type=float, nargs="*", default=[2.0, 4.0, 8.0])
    p.add_argument("--no-size-bias", action="store_true")
    p.add_argument("--foveated-layers", type=int, nargs="*", default=None,
                   help=f"block indices (0..{DEPTH - 1}) that are foveated/local; the rest use "
                        "full attention. Default: all blocks")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="./runs")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--resume", action="store_true",
                   help="continue from <out>/<tag>.pt if it exists (otherwise start fresh)")
    p.add_argument("--fake-data", type=int, default=0, metavar="N",
                   help="use N random CIFAR-shaped images instead of CIFAR-100 (smoke tests)")
    return p.parse_args(argv)


def run_tag(a):
    """File name for a run; differs whenever the model, ablation or seed differs."""
    if a.attn == "full":
        tag = "full"
    else:
        tag = f"{a.attn}_L{a.levels}_r{'-'.join(f'{r:g}' for r in a.radii)}"
        if a.no_size_bias:
            tag += "_nobias"
        if a.foveated_layers is not None:
            tag += "_layers" + ("-".join(map(str, a.foveated_layers)) or "none")
    if a.fake_data:
        tag += "_fake"
    return f"{tag}_s{a.seed}"


def build_model(a):
    fov = a.attn != "full"
    return FoViT(img_size=32, patch_size=2, num_classes=100, dim=192, depth=DEPTH, num_heads=3,
                 drop_path=0.1, num_levels=a.levels if fov else 1,
                 radii=tuple(a.radii) if fov else (), size_bias=not a.no_size_bias,
                 foveated_layers=a.foveated_layers if fov else None,
                 local_only=a.attn == "local")


def device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)          # also seeds CUDA / MPS


def rng_state():
    s = dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())
    if torch.cuda.is_available():
        s["cuda"] = torch.cuda.get_rng_state_all()
    return s


def set_rng_state(s):
    random.setstate(s["python"])
    np.random.set_state(s["numpy"])
    torch.set_rng_state(s["torch"])
    if "cuda" in s and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s["cuda"])


def atomic_save(obj, path, saver):
    tmp = path + ".tmp"
    saver(obj, tmp)
    os.replace(tmp, path)            # a crash mid-write never leaves a broken file


def save_json(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f, indent=1)


def datasets(a):
    mean, std = (0.507, 0.487, 0.441), (0.267, 0.256, 0.276)
    train_tf = T.Compose([T.RandomCrop(32, padding=4), T.RandomHorizontalFlip(),
                          T.TrivialAugmentWide(), T.ToTensor(), T.Normalize(mean, std)])
    test_tf = T.Compose([T.ToTensor(), T.Normalize(mean, std)])
    if a.fake_data:
        mk = lambda n, tf, s: torchvision.datasets.FakeData(n, (3, 32, 32), 100, tf, random_offset=s)
        return mk(a.fake_data, train_tf, 0), mk(max(a.fake_data // 4, 1), test_tf, 10 ** 6)
    return (torchvision.datasets.CIFAR100(a.data, True, train_tf, download=True),
            torchvision.datasets.CIFAR100(a.data, False, test_tf, download=True))


def main(argv=None):
    a = get_args(argv)
    dev = device()
    seed_everything(a.seed)
    train, test = datasets(a)
    gen = torch.Generator().manual_seed(a.seed)      # shuffling + per-worker augmentation seeds
    tl = torch.utils.data.DataLoader(train, a.bs, shuffle=True, num_workers=a.workers,
                                     drop_last=True, generator=gen, pin_memory=dev == "cuda",
                                     persistent_workers=False)
    vl = torch.utils.data.DataLoader(test, 256, num_workers=a.workers, pin_memory=dev == "cuda")
    if len(tl) == 0:
        raise SystemExit(f"--bs {a.bs} is larger than the training set ({len(train)} images)")

    model = build_model(a).to(dev)
    first = next((b.attn for b in model.blocks if not b.attn.full), model.blocks[0].attn)
    print(first)
    print(f"params: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M on {dev}")
    kpq = float(first.keys_per_query().mean())

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps, warm = a.epochs * len(tl), min(5, a.epochs) * len(tl)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(steps - warm, 1))))

    tag = run_tag(a)
    os.makedirs(a.out, exist_ok=True)
    json_path, ckpt_path = os.path.join(a.out, f"{tag}.json"), os.path.join(a.out, f"{tag}.pt")
    log, start = [], 0
    if a.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
        if ck["args"]["epochs"] != a.epochs:
            raise SystemExit(f"{ckpt_path} was trained for --epochs {ck['args']['epochs']}; "
                             f"resume with the same value (got {a.epochs})")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"]); set_rng_state(ck["rng"]); gen.set_state(ck["gen"])
        log, start = ck["log"], ck["epoch"]
        print(f"resumed {tag} at epoch {start}/{a.epochs}")
    elif a.resume:
        print(f"no checkpoint at {ckpt_path}, starting fresh")

    def write_json(done):
        info = dict(args=vars(a), tag=tag, keys_per_query=kpq, device=dev, done=done, log=log)
        atomic_save(info, json_path, save_json)

    for ep in range(start, a.epochs):
        model.train(); t0 = time.time(); tot = 0.0
        for x, y in tl:
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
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
        atomic_save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                         rng=rng_state(), gen=gen.get_state(), epoch=ep + 1, log=log, args=vars(a)),
                    ckpt_path, torch.save)
        write_json(done=ep + 1 == a.epochs)
    if start >= a.epochs:
        print(f"{tag} already finished ({a.epochs} epochs)")
        write_json(done=True)


if __name__ == "__main__":
    main()
