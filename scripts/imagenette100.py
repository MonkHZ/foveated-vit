"""FoViT on all of Imagenette. Launch with the self-contained GPU notebook."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
import time

import torch
from torch import nn
from torch.nn import functional as F
from torchvision import datasets
from torchvision.transforms import functional as TF

from fovit.learned_fixation import AdaptiveFoViT
from fovit.vit import FoViT
from scripts.imagenette_scale import LEVELS, corrupt, save


VARIANTS = ("full", "delayed", "prior", "soft", "delayed_soft", "fixation")
LOCAL = {"prior": (6, 7, 8), "delayed": (0, 1, 2), "delayed_soft": (0, 1, 2),
         "fixation": (6, 7, 8), "full": (), "soft": ()}
EPOCHS = 100
BATCH = 128
STEPS = math.ceil(9469 / BATCH)
SEVERITIES = tuple(range(1, 6))
SPEC = dict(dataset="imagenette2-160", train=9469, val=3925, image=128, patch=8, dim=192,
            depth=9, heads=3, mlp_ratio=2, epochs=EPOCHS, batch=BATCH, lr=.001, decay=.05,
            variants=list(VARIANTS), severities=list(SEVERITIES), corruptions=list(LEVELS))


def source_hash():
    root = Path(__file__).resolve().parents[1]
    files = ("fovit/attention.py", "fovit/geometry.py", "fovit/vit.py",
             "fovit/learned_fixation.py", "scripts/imagenette_scale.py",
             "scripts/imagenette_fixation.py", "scripts/imagenette100.py")
    return hashlib.sha256("".join((root / f).read_text(encoding="utf8") for f in files).encode()).hexdigest()


def make_model(name, seed):
    torch.manual_seed(seed)
    full = name == "full"
    model = FoViT(img_size=128, patch_size=8, num_classes=10, dim=192, depth=9,
                  num_heads=3, mlp_ratio=2., drop_path=.08, num_levels=1 if full else 4,
                  radii=() if full else (2., 4., 8.), cls_view="full", local_layers=LOCAL[name],
                  falloff="soft" if name in ("soft", "delayed_soft") else "hard")
    # The same compact convolutional stem for every arm. 128 -> 64 -> 32 -> 16.
    model.patch_embed = nn.Sequential(
        nn.Conv2d(3, 32, 3, 2, 1, bias=False), nn.BatchNorm2d(32), nn.GELU(),
        nn.Conv2d(32, 64, 3, 2, 1, bias=False), nn.BatchNorm2d(64), nn.GELU(),
        nn.Conv2d(64, 192, 3, 2, 1))
    return AdaptiveFoViT(model) if name == "fixation" else model


def dataset(root="data"):
    """Read each JPEG once. Do not balance, subsample, or discard the partial batch."""
    folder = Path(root) / "imagenette2-160"
    if not folder.exists():
        datasets.Imagenette(root, size="160px", download=True)
    parts = []
    for split, count in (("train", 9469), ("val", 3925)):
        ds = datasets.ImageFolder(folder / split)
        if len(ds) != count or len(ds.classes) != 10:
            raise ValueError(f"Unexpected {split} set with {len(ds)} images")
        if parts and ds.class_to_idx != classes:
            raise ValueError("Train and validation labels differ")
        classes = ds.class_to_idx
        names = [Path(path).relative_to(folder).as_posix() for path, _ in ds.samples]
        digest = hashlib.sha256(json.dumps(names).encode()).hexdigest()
        side = 160 if split == "train" else 128
        x = torch.empty(count, 3, side, side, dtype=torch.uint8)
        print("Loading", split, count, digest[:12], flush=True)
        for i, (im, _) in enumerate(ds):
            x[i] = TF.pil_to_tensor(TF.center_crop(TF.resize(im, 160), side))
        parts.append((x, torch.tensor(ds.targets), digest))
    return parts


def lr_at(step):
    warm = 5 * STEPS
    if step < warm:
        return SPEC["lr"] * (.01 + .99 * (step+1) / warm)
    phase = (step - warm) / (EPOCHS * STEPS - warm - 1)
    return SPEC["lr"] * (.01 + .495 * (1 + math.cos(phase * math.pi)))


class Augment:
    """One random crop, flip, color jitter and label mix shared by all six models."""
    def __init__(self, device):
        pos = (torch.arange(128, device=device, dtype=torch.float32)+.5) / 128
        self.grid = torch.stack(torch.meshgrid(pos, pos, indexing="xy"), dim=-1)
        self.mean = torch.tensor([.485, .456, .406], device=device)[None, :, None, None]
        self.std = torch.tensor([.229, .224, .225], device=device)[None, :, None, None]

    def normalize(self, x):
        return ((x-self.mean) / self.std).contiguous(memory_format=torch.channels_last)

    def __call__(self, x, y, g, epoch):
        b = len(y)
        r = torch.rand((b, 1, 1, 10), device=x.device, generator=g)
        extent = (.67 + .33*r[..., :1] + .12*(r[..., 1:3]-.5)).clamp(.6, 1)
        offset = (1-extent)*r[..., 3:5]
        xy = (self.grid*extent + offset)*2-1
        xy[..., 0] *= torch.where(r[..., 5] < .5, -1., 1.)
        x = F.grid_sample(x.float()/255., xy, padding_mode="border", align_corners=False)
        gain = (.8 + .4*r[..., 6:7] + .16*(r[..., 7:10]-.5)).permute(0,3,1,2)
        x = self.normalize((x*gain).clamp(0., 1.))
        t = F.one_hot(y, 10).float()*.95+.005
        if epoch < 90:
            # Moderate mixup, often almost a clean image. Pair by reversing the shuffled batch.
            w = (torch.rand((), device=x.device, generator=g)**4)*.5
            x = torch.lerp(x, x.flip(0), w)
            t = torch.lerp(t, t.flip(0), w)
        return x, t


def build_arm(name, seed, device, dtype):
    model = make_model(name, seed).to(device)
    net = model.backbone if name == "fixation" else model
    net.patch_embed.to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(model.parameters(), lr=SPEC["lr"], weight_decay=SPEC["decay"],
                            fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16, init_scale=1024.)
    return model, opt, scaler


def update(arm, images, targets, lr, dtype):
    model, opt, scaler = arm
    opt.param_groups[0]["lr"] = lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast(images.device.type, dtype=dtype, enabled=dtype != torch.float32):
        pred = model(images)
        loss = F.cross_entropy(pred.float(), targets)
    scaler.scale(loss).backward()
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
    scaler.step(opt)
    scaler.update()
    return loss.detach()


def epoch_step(arms, data, aug, epoch, seed, dtype):
    x, y = data
    for name, (m, _, _) in arms.items():
        m.train()
        if name == "fixation":
            m.temperature = max(.4, 1.-.008*epoch)
            m.explore = epoch < 80
    # Epoch-indexed random streams make restarting at an epoch boundary reproducible.
    torch.manual_seed(10000*seed + epoch)
    g = torch.Generator(device=x.device).manual_seed(10000*seed + epoch + 5000)
    ids = torch.randperm(len(y), generator=g, device=x.device)
    losses = torch.zeros(len(arms), device=x.device)
    for step, ij in enumerate(ids.split(BATCH)):
        xb, tb = aug(x[ij], y[ij], g, epoch)
        lr = lr_at(epoch*STEPS + step)
        for i, arm in enumerate(arms.values()):
            losses[i] += len(ij)*update(arm, xb, tb, lr, dtype)
        if epoch == 0 and step in (0, 19, 39, 59):
            torch.cuda.synchronize() if x.is_cuda else None
            print(f"Seed {seed}, epoch 1, all six models completed batch {step+1}/{STEPS}", flush=True)
    result = dict(zip(arms, (losses / len(y)).tolist()))
    if any(not math.isfinite(v) for v in result.values()):
        raise FloatingPointError(f"Invalid train loss {result}")
    return result


@torch.inference_mode()
def accuracy(arms, x, y, aug, dtype):
    """One top-1 prediction per image, no checkpoint selection or test-time augmentation."""
    for m, _, _ in arms.values():
        m.eval()
    scores = torch.zeros(len(arms), dtype=torch.int64, device=aug.mean.device)
    locations = []
    with torch.autocast(aug.mean.device.type, dtype=dtype, enabled=dtype != torch.float32):
        for i in range(0, len(y), BATCH):
            xb = x[i:i+BATCH].to(aug.mean.device)
            xb = aug.normalize(xb.float()/255. if xb.dtype == torch.uint8 else xb)
            yb = y[i:i+BATCH].to(aug.mean.device)
            for j, (name, (m, _, _)) in enumerate(arms.items()):
                if name == "fixation":
                    logits, indices = m(xb, return_choices=True)
                    locations.append(indices.cpu())
                else:
                    logits = m(xb)
                scores[j] += (logits.argmax(-1) == yb).sum()
    histogram = []
    if locations:
        histogram = [v.bincount(minlength=25).tolist() for v in torch.cat(locations).T]
    return dict(zip(arms, (scores.double() * (100 / len(y))).tolist())), histogram


def degraded(x, name, level, device):
    """Use the same corruption levels as the pilot. Blur is separable to bound memory."""
    if name != "blur":
        return corrupt(x.float()/255., name, level)
    sigma = LEVELS[name][level-1] * x.size(-1) / 32.
    radius = int(3*sigma+.5)
    k = torch.arange(-radius, radius+1, device=device, dtype=torch.float32)
    k = torch.softmax(-.5*(k/sigma)**2, 0)
    out = torch.empty_like(x, dtype=torch.float32)
    for i in range(0, len(x), BATCH):
        xb = x[i:i+BATCH].to(device).float().flatten(0, 1)[:, None]/255.
        xb = F.conv2d(F.pad(xb,(radius,radius,0,0),mode="reflect"), k[None,None,None,:])
        xb = F.conv2d(F.pad(xb,(0,0,radius,radius),mode="reflect"), k[None,None,:,None])
        out[i:i+BATCH] = xb.reshape(-1, 3, x.size(-2), x.size(-1)).cpu()
    return out


def summarize(scores, levels):
    keys = [f"{k}_{s}" for k in LEVELS for s in levels]
    if not {"clean", *keys} <= scores.keys():
        raise ValueError("Incomplete evaluation")
    return {v: dict(clean=scores["clean"][v], degraded=statistics.mean(scores[k][v] for k in keys),
                    **{c: statistics.mean(scores[f"{c}_{s}"][v] for s in levels) for c in LEVELS})
            for v in VARIANTS}


def evaluate(folder, arms, val, aug, dtype, epoch, seed, levels):
    x, y, _ = val
    path = folder / f"eval-{epoch:03d}.json"
    report = json.loads(path.read_text()) if path.exists() else dict(
        seed=seed, epoch=epoch, levels=levels, images=len(y), scores={})
    scores = report["scores"]
    if "clean" not in scores:
        scores["clean"], report["window_counts"] = accuracy(arms, x, y, aug, dtype)
        save(path, report)
        print("Clean", {k:round(v,2) for k,v in scores["clean"].items()}, flush=True)
    for name in LEVELS:
        for level in levels:
            key = f"{name}_{level}"
            if key not in scores:
                batch = degraded(x, name, level, aug.mean.device)
                scores[key], _ = accuracy(arms, batch, y, aug, dtype)
                del batch
                save(path, report)
        print(f"Validated {name} at {len(levels)} severity levels", flush=True)
    report["summary"] = summarize(scores, levels)
    save(path, report)
    for v, r in report["summary"].items():
        print(f"s{seed} epoch {epoch} {v} clean {r['clean']:.2f} degraded {r['degraded']:.2f}", flush=True)
    return report


def checkpoint(arms, epoch, history, identity, path):
    states = {name: (m.state_dict(), opt.state_dict(), scaler.state_dict())
              for name, (m, opt, scaler) in arms.items()}
    save(path, dict(identity=identity, epoch=epoch, history=history, arms=states))


def restore(arms, identity, path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    if state["identity"] != identity or set(state["arms"]) != set(arms):
        raise ValueError("Checkpoint does not match this run")
    for name, objects in arms.items():
        for obj, saved in zip(objects, state["arms"][name]):
            obj.load_state_dict(saved)
    return state["epoch"], state["history"]


def preflight(device, dtype):
    """Catch shape, precision and policy gradient failures before committing to the queue."""
    x = torch.randn(4, 3, 128, 128, device=device)
    target = F.one_hot(torch.arange(4, device=device), 10).float()
    for name in VARIANTS:
        arm = build_arm(name, 1, device, dtype)
        m, opt, scaler = arm
        before = m.policies[0].query.weight.detach().clone() if name == "fixation" else None
        if not torch.isfinite(update(arm, x, target, .0001, dtype)):
            raise RuntimeError(f"Invalid loss in {name}")
        if name == "fixation":
            if torch.equal(before, m.policies[0].query.weight):
                raise RuntimeError("Fixation selector did not update")
            m.eval()
            with torch.no_grad():
                dense = m(x, dense_reference=True)
                fast = m(x)
                torch.testing.assert_close(dense, fast, atol=2e-4, rtol=2e-4)
        opt.zero_grad(set_to_none=True)
        del m, arm, opt, scaler
        print("Passed", name, flush=True)


def run_seed(folder, data, seed, device, dtype):
    folder = Path(folder)/f"seed-{seed}"
    folder.mkdir(exist_ok=True, parents=True)
    train, val = data
    identity = dict(spec=SPEC, seed=seed, code=source_hash(), train_id=train[2], val_id=val[2],
                    precision=str(dtype))
    manifest = folder / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise RuntimeError(f"Run configuration changed in {folder}. Use a new folder.")
    save(manifest, identity)
    done = folder / "eval-100.json"
    if done.exists() and "summary" in json.loads(done.read_text()):
        print(f"Seed {seed} already finished", flush=True)
        return json.loads(done.read_text())
    arms = {name: build_arm(name, seed, device, dtype) for name in VARIANTS}
    aug = Augment(device)
    latest = folder / "latest.pt"
    start, history = restore(arms, identity, latest) if latest.exists() else (0, [])
    print(f"Seed {seed} starting after epoch {start}. Checkpoints in {folder}", flush=True)
    # An interrupted evaluation can be resumed from the saved model without training again.
    if start in (1, 10, 50, 100):
        report = evaluate(folder, arms, val, aug, dtype, start, seed, SEVERITIES if start==100 else (3,))
    for ep in range(start, EPOCHS):
        tic = time.perf_counter()
        losses = epoch_step(arms, train[:2], aug, ep, seed, dtype)
        elapsed = time.perf_counter()-tic
        num = ep + 1
        history.append(dict(epoch=num, seconds=elapsed, loss=losses, gpu=torch.cuda.get_device_name()))
        line = " ".join(f"{v}={x:.3f}" for v,x in losses.items())
        print(f"Seed {seed} epoch {num}/100 · {elapsed:.1f}s · {line}", flush=True)
        if num == 1 or num % 5 == 0:
            checkpoint(arms, num, history, identity, latest)
            save(folder / "history.json", history)
        if num in (1, 10, 50, 100):
            report = evaluate(folder, arms, val, aug, dtype, num, seed, SEVERITIES if num==100 else (3,))
        elif num in (25, 75):
            clean, _ = accuracy(arms, val[0], val[1], aug, dtype)
            save(folder / f"clean-{num}.json", clean)
            print("Clean", {k:round(v,2) for k,v in clean.items()}, flush=True)
    return report


def compare(reports):
    """Only compare complete evaluations at a common epoch and severity set."""
    if not reports or len({r["seed"] for r in reports}) != len(reports):
        raise ValueError("Missing or repeated seed")
    if len({(r["epoch"], tuple(r["levels"]), r["images"]) for r in reports}) != 1:
        raise ValueError("Mismatched evaluation settings")
    table = []
    for v in VARIANTS:
        row = dict(variant=v, seeds=len(reports), epoch=reports[0]["epoch"])
        for metric in ("clean", "degraded", *LEVELS):
            values = [r["summary"][v][metric] for r in reports]
            row[metric] = statistics.mean(values)
            if metric in ("clean", "degraded"):
                row[metric+"_sd"] = statistics.stdev(values) if len(values) > 1 else None
                row[metric+"_vs_full"] = row[metric]-statistics.mean(
                    r["summary"]["full"][metric] for r in reports)
        table.append(row)
    return table


def run(out, seeds=(1,2,3), root="data"):
    if not torch.cuda.is_available():
        raise RuntimeError("A Colab GPU runtime is required")
    device = torch.device("cuda")
    torch.set_num_threads(2)
    # Keep scaler state and precision compatible when a runtime changes GPU type.
    dtype = torch.float16
    print("Device", torch.cuda.get_device_name(), "precision", dtype, "torch", torch.__version__, flush=True)
    preflight(device, dtype)
    train, val = dataset(root)
    train = train[0].to(device), train[1].to(device), train[2]
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for seed in seeds:
        reports.append(run_seed(out, (train,val), seed, device, dtype))
        table = compare(reports)
        save(out / "comparison.json", dict(seeds=[r["seed"] for r in reports], rows=table))
        print("Finished seeds", [r["seed"] for r in reports], flush=True)
        for row in table:
            print(f"{row['variant']} clean {row['clean']:.2f} degraded {row['degraded']:.2f}", flush=True)
    return table
