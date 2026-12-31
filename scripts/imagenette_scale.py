"""Matched image-scale and peripheral timing experiments. Run from the Colab notebook."""
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import math
import statistics
import time

import torch
from torch.nn import functional as F
from torchvision import datasets
from torchvision.io import decode_jpeg, encode_jpeg
from torchvision.transforms import functional as TF

from fovit.vit import FoViT


# Entries are the indices where patch queries have NO periphery. CLS stays global.
LOCAL = dict(full=(), prior=(6, 7, 8), delayed=(0, 1, 2), soft=(),
             local=tuple(range(9)), hard=(), prior5=(5, 6, 7, 8), delayed_soft=(0, 1, 2))
LEVELS = dict(noise=(.04, .06, .08, .09, .10), blur=(.4, .6, .7, .8, 1.),
              contrast=(.75, .5, .4, .3, .15), jpeg=(80, 65, 58, 50, 40),
              pixelate=(.95, .9, .85, .75, .65), occlusion=(4, 8, 12, 16, 20))


@dataclass(frozen=True)
class Config:
    sizes: tuple = (64, 128)
    variants: tuple = ("full", "prior", "delayed", "soft", "local", "hard")
    seeds: tuple = (1,)
    severities: tuple = (3,)
    train_per_class: int = 48
    val_per_class: int = 20
    epochs: int = 5
    batch: int = 16
    dim: int = 64
    heads: int = 2
    lr: float = .001
    patch: int = 4
    split_seed: int = 2026
    fixed_levels: int = 0

    def __post_init__(self):
        if not self.variants or not set(self.variants) <= LOCAL.keys():
            raise ValueError("Unknown variant or empty list")
        if not self.severities or not set(self.severities) <= set(range(1, 6)):
            raise ValueError("Use severities 1 through 5")
        if not self.sizes or any(n not in (32, 64, 128) or n % self.patch for n in self.sizes):
            raise ValueError("Use sizes 32, 64 or 128 divisible by patch")
        if not self.seeds or min(self.batch, self.epochs, self.val_per_class, self.train_per_class) < 1:
            raise ValueError("Need seeds and positive sample, batch and epoch counts")


def network(cfg, size, variant):
    levels = cfg.fixed_levels or int(math.log2(size // cfg.patch))
    if variant == "full":
        levels = 1
    return FoViT(img_size=size, patch_size=cfg.patch, num_classes=10, dim=cfg.dim,
                 depth=9, num_heads=cfg.heads, mlp_ratio=2., stem="conv", drop_path=.05,
                 num_levels=levels, radii=tuple(2**i for i in range(1, levels)),
                 local_layers=LOCAL[variant], cls_view="full",
                 falloff="soft" if variant in ("soft", "delayed_soft") else "hard")


def sample(root, split, count, seed):
    root = Path(root)
    folder = root / "imagenette2-160"
    if not folder.exists():
        datasets.Imagenette(root, size="160px", download=True)
    ds = datasets.ImageFolder(folder / split)
    labels = torch.tensor(ds.targets)
    g = torch.Generator().manual_seed(seed)
    ids = []
    for c in range(10):
        group = (labels == c).nonzero().flatten()
        if len(group) < count:
            raise ValueError(f"Only {len(group)} examples of class {c} in {split}")
        ids.extend(group[torch.randperm(len(group), generator=g)[:count]].tolist())
    x = torch.stack([TF.pil_to_tensor(TF.center_crop(TF.resize(ds[i][0], 160), 144)) for i in ids])
    names = [Path(ds.samples[i][0]).name for i in ids]
    return x, labels[ids], hashlib.sha256(json.dumps(names).encode()).hexdigest()


def views(images, size, g=None):
    # Same field of view, random offsets and flips at every resolution.
    if g is None:
        x = images[:, :, 8:136, 8:136]
    else:
        pos = torch.randint(17, (len(images), 2), generator=g)
        flip = torch.rand(len(images), generator=g) < .5
        crops = [im[:, i:i+128, j:j+128] for im, (i, j) in zip(images, pos.tolist())]
        x = torch.stack([c.flip(-1) if f else c for c, f in zip(crops, flip.tolist())])
    x = x.float() / 255.
    return F.interpolate(x, size=size, mode="area") if size != 128 else x


def corrupt(x, name, level):
    n = x.size(-1)
    v = LEVELS[name][level - 1]
    g = torch.Generator().manual_seed(1000 + level)
    if name == "noise":
        return (x + v * torch.randn(x.shape, generator=g)).clamp(0, 1)
    if name == "blur":
        sigma = v * n / 32
        return TF.gaussian_blur(x, 2 * int(3 * sigma + .5) + 1, sigma)
    if name == "contrast":
        mean = x.mean((1, 2, 3), keepdim=True)
        return (x - mean) * v + mean
    if name == "jpeg":
        u8 = (255 * x).round().byte()
        return torch.stack([decode_jpeg(encode_jpeg(im, quality=v)) for im in u8]).float() / 255
    if name == "pixelate":
        return F.interpolate(F.interpolate(x, size=round(n*v), mode="area"), size=n, mode="nearest")
    out = x.clone()
    side = round(n * v / 32)
    pos = (torch.rand(len(x), 2, generator=g) * (n - side + 1)).long()
    for im, (i, j) in zip(out, pos.tolist()):
        im[:, i:i+side, j:j+side] = .5
    return out


def normalize(x):
    mean = x.new_tensor([.485, .456, .406])[None, :, None, None]
    std = x.new_tensor([.229, .224, .225])[None, :, None, None]
    return (x - mean) / std


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(obj, tmp)
    else:
        tmp.write_text(json.dumps(obj, indent=2), encoding="utf8")
    tmp.replace(path)


def train(model, data, cfg, size, seed, dtype, checkpoint):
    images, labels, _ = data
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024)
    steps = math.ceil(len(images) / cfg.batch)
    total = steps * cfg.epochs
    warm = max(1, total // 10)
    start, elapsed, losses = 0, 0., []
    if checkpoint.exists():
        ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        scaler.load_state_dict(ck["scaler"])
        start, elapsed, losses = ck["epoch"], ck["seconds"], ck["losses"]
    for epoch in range(start, cfg.epochs):
        torch.manual_seed(seed + epoch * 101)
        g = torch.Generator().manual_seed(seed + epoch * 101)
        model.train()
        torch.cuda.synchronize()
        tic = time.perf_counter()
        loss_sum = torch.zeros((), device="cuda")
        for j, ids in enumerate(torch.randperm(len(images), generator=g).split(cfg.batch)):
            i = epoch * steps + j
            phase = max(i - warm, 0) / max(total - warm - 1, 1)
            lr = cfg.lr * min((i+1)/warm, 1.) * (.55 + .45 * math.cos(math.pi * phase))
            opt.param_groups[0]["lr"] = lr
            xb = normalize(views(images[ids], size, g).cuda())
            yb = labels[ids].cuda()
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=dtype):
                loss = F.cross_entropy(model(xb), yb, label_smoothing=.1)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.detach() * len(ids)
        losses.append(loss_sum.item() / len(images))
        if not math.isfinite(losses[-1]):
            raise FloatingPointError("Nonfinite training loss")
        elapsed += time.perf_counter() - tic
        save(checkpoint, dict(model=model.state_dict(), opt=opt.state_dict(), scaler=scaler.state_dict(),
                              epoch=epoch+1, seconds=elapsed, losses=losses))
    return elapsed, losses


@torch.inference_mode()
def measure(model, x, y, cfg, dtype):
    model.eval()
    def predict(images):
        with torch.autocast("cuda", dtype=dtype):
            return model(normalize(images.cuda())).argmax(1)

    def accuracy(images):
        guesses = torch.cat([predict(b) for b in images.split(cfg.batch)]).cpu()
        return 100 * (guesses == y).double().mean().item()

    scores = {"clean": accuracy(x)}
    for name in LEVELS:
        for level in cfg.severities:
            scores[f"{name}_{level}"] = accuracy(corrupt(x, name, level))
    scores["degraded"] = statistics.mean(v for k, v in scores.items() if k != "clean")
    batch = x[:cfg.batch].cuda()
    times = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = time.perf_counter()
        predict(batch)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    scores["images_per_second"] = len(batch) / statistics.median(times[2:])
    return scores


def interactions(rows):
    table = {(r["seed"], r["size"], r["variant"]): r for r in rows}
    sizes = sorted({r["size"] for r in rows})
    if len(sizes) < 2:
        return []
    results = []
    for seed in sorted({r["seed"] for r in rows}):
        for control in ("local", "full", "delayed", "hard"):
            pair = [(seed, n, v) for n in (sizes[0], sizes[-1]) for v in ("prior", control)]
            if all(p in table for p in pair):
                a, b, c, d = [table[p] for p in pair]
                results.append(dict(seed=seed, control=control, small=sizes[0], large=sizes[-1],
                                    **{k: (c[k]-d[k]) - (a[k]-b[k]) for k in ("clean", "degraded")}))
    return results


def run(cfg=Config(), root="data", out="runs/imagenette"):
    if not torch.cuda.is_available():
        raise RuntimeError("Select a GPU runtime in Colab before training.")
    torch.set_num_threads(2)
    train_data = sample(root, "train", cfg.train_per_class, cfg.split_seed)
    val, y, val_id = sample(root, "val", cfg.val_per_class, cfg.split_seed+1)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    info = dict(config=asdict(cfg), train_id=train_data[2], val_id=val_id,
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), precision=str(dtype))
    files = (Path(__file__), *(Path(__file__).resolve().parents[1] / "fovit" / f"{m}.py"
                              for m in ("attention", "vit", "geometry")))
    info["source"] = hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()
    tag = hashlib.sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()[:12]
    folder = Path(out) / tag
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / "fovit-imagenette.json"
    rows = json.loads(target.read_text())["rows"] if target.exists() else []
    print("Results in", folder, "on", info["gpu"], flush=True)
    for seed in cfg.seeds:
        for size in cfg.sizes:
            x = views(val, size)
            for variant in cfg.variants:
                name = f"{size}-{variant}-s{seed}"
                if any(r["name"] == name for r in rows):
                    continue
                print("Training", name, flush=True)
                torch.manual_seed(seed)
                model = network(cfg, size, variant).cuda()
                torch.cuda.reset_peak_memory_stats()
                seconds, losses = train(model, train_data, cfg, size, seed, dtype, folder / (name+".pt"))
                scores = measure(model, x, y, cfg, dtype)
                row = dict(name=name, size=size, variant=variant, seed=seed,
                           train_seconds=seconds, losses=losses, **scores,
                           peak_mib=torch.cuda.max_memory_allocated()/2**20)
                rows.append(row)
                save(target, dict(**info, rows=rows, interactions=interactions(rows)))
                print(f"{name}  clean {scores['clean']:.2f}  degraded {scores['degraded']:.2f}"
                      f"  train {seconds:.1f}s  inference {scores['images_per_second']:.0f} img/s", flush=True)
                del model
    return target
