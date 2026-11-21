"""Accuracy of trained checkpoints on degraded CIFAR-100 test images.

    python scripts/eval_degraded.py                       # all runs/*/*.ckpt.pt
    python scripts/eval_degraded.py --ckpts runs/full_1/full.ckpt.pt runs/fov_1/*.ckpt.pt

Corruptions are generated here, not downloaded. Noise, blur, contrast, JPEG and
pixelate reuse the CIFAR-10/100-C severity parameters (Hendrycks & Dietterich
2019) but are simpler re-implementations, so numbers are close to, not equal
to, the official CIFAR-100-C. Occlusion (a gray square at a random position)
is extra. Every corruption uses a fixed seed, so all models see the exact same
images. Results go to runs/robustness.json.
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms.functional as TF
from torchvision.io import decode_jpeg, encode_jpeg

from fovit.vit import FoViT

MEAN = torch.tensor((0.507, 0.487, 0.441)).view(1, 3, 1, 1)
STD = torch.tensor((0.267, 0.256, 0.276)).view(1, 3, 1, 1)


def gen(seed):
    return torch.Generator().manual_seed(seed)


def gaussian_noise(x, s, g):
    return (x + torch.randn(x.shape, generator=g) * s).clamp(0, 1)


def gaussian_blur(x, s, g):
    k = 2 * int(3 * s + 0.5) + 1
    return TF.gaussian_blur(x, [k, k], [s, s])


def contrast(x, c, g):
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * c + m).clamp(0, 1)


def jpeg(x, q, g):
    u8 = (x * 255).round().to(torch.uint8)
    return torch.stack([decode_jpeg(encode_jpeg(im, quality=q)) for im in u8]).float() / 255


def pixelate(x, c, g):
    n = max(1, round(32 * c))
    return F.interpolate(F.interpolate(x, size=n, mode="area"), size=32, mode="nearest")


def occlusion(x, size, g):
    x = x.clone()
    pos = torch.randint(0, 32 - size + 1, (len(x), 2), generator=g)
    for i, (r, c) in enumerate(pos.tolist()):
        x[i, :, r:r + size, c:c + size] = 0.5
    return x


# name -> (fn, severities 1..5)
CORRUPTIONS = {
    "gaussian_noise": (gaussian_noise, [0.04, 0.06, 0.08, 0.09, 0.10]),
    "gaussian_blur": (gaussian_blur, [0.4, 0.6, 0.7, 0.8, 1.0]),
    "contrast": (contrast, [0.75, 0.5, 0.4, 0.3, 0.15]),
    "jpeg": (jpeg, [80, 65, 58, 50, 40]),
    "pixelate": (pixelate, [0.95, 0.9, 0.85, 0.75, 0.65]),
    "occlusion": (occlusion, [4, 8, 12, 16, 20]),
}


def load_model(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    a = ck["args"]
    fov = a["attn"] == "foveated"
    model = FoViT(img_size=32, patch_size=2, num_classes=100, dim=192, depth=9, num_heads=3,
                  drop_path=0.1, num_levels=a["levels"] if fov else 1,
                  radii=tuple(a["radii"]) if fov else (), size_bias=not a["no_size_bias"],
                  cls_view=a.get("cls_view", "coarse"))
    model.load_state_dict(ck["model"])
    return model.to(dev).eval(), a, ck["epoch"]


@torch.no_grad()
def accuracy(model, x, y, dev, bs=500):
    correct = 0
    for i in range(0, len(x), bs):
        xb = ((x[i:i + bs] - MEAN) / STD).to(dev)
        correct += (model(xb).argmax(1).cpu() == y[i:i + bs]).sum().item()
    return correct / len(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpts", nargs="*", default=None)
    p.add_argument("--data", default="./data")
    p.add_argument("--out", default="runs/robustness.json")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    paths = a.ckpts or sorted(glob.glob("runs/*/*.ckpt.pt"))
    paths = [q for q in paths if "speed" not in q and "interrupted" not in q]

    test = torchvision.datasets.CIFAR100(a.data, False, download=True)
    x = torch.tensor(test.data).permute(0, 3, 1, 2).float() / 255  # N,3,32,32 in [0,1]
    y = torch.tensor(test.targets)

    models = {}
    for q in paths:
        m, args, ep = load_model(q, dev)
        # folder alone when it holds one checkpoint (runs/full_1), else folder/tag (runs/sweep_1)
        folder = os.path.basename(os.path.dirname(q))
        multi = len(glob.glob(os.path.join(os.path.dirname(q), "*.ckpt.pt"))) > 1
        name = f"{folder}/{os.path.basename(q)[:-len('.ckpt.pt')]}" if multi else folder
        models[name] = (m, args)
        print(f"loaded {name}: {args['attn']} seed {args['seed']} epoch {ep}", flush=True)

    res = {n: {"attn": ar["attn"], "seed": ar["seed"], "radii": ar["radii"], "levels": ar["levels"],
               "clean": accuracy(m, x, y, dev)}
           for n, (m, ar) in models.items()}
    print("clean:", {n: round(r["clean"] * 100, 2) for n, r in res.items()}, flush=True)
    for ci, (cname, (fn, sevs)) in enumerate(CORRUPTIONS.items()):
        for si, s in enumerate(sevs):
            xc = fn(x, s, gen(1000 * ci + si))
            for n, (m, _) in models.items():
                res[n].setdefault(cname, []).append(accuracy(m, xc, y, dev))
        print(cname, {n: round(st.mean(res[n][cname]) * 100, 2) for n in models}, flush=True)

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(dict(severities={c: v[1] for c, v in CORRUPTIONS.items()}, results=res), f, indent=1)
    print(f"saved {a.out}")


if __name__ == "__main__":
    main()
