"""Evaluate exported Colab models on new photos. No fitting or model selection.

python -m scripts.imagenette_holdout --weights fovit-imagenette-weights.pt \
    --pilot fovit-imagenette.json --out runs/holdout-s1.json
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics

import numpy as np
import torch
from torchvision.datasets import ImageFolder

from scripts.imagenette_scale import Config, LEVELS, corrupt, network, normalize, sample, save, views
from scripts.imagenette_fixation import Fixation


def split_indices(labels, skip, take, seed):
    """Continue the same per-class permutation used by imagenette_scale.sample."""
    g = torch.Generator().manual_seed(seed)
    pilot, new = [], []
    for c in range(10):
        group = (labels == c).nonzero().flatten()
        if take < 1 or len(group) < skip + take:
            raise ValueError("Need enough unused validation photos in every class")
        ids = group[torch.randperm(len(group), generator=g)]
        pilot.extend(ids[:skip].tolist())
        new.extend(ids[skip:skip+take].tolist())
    return pilot, new


def holdout(root, cfg, expected, take):
    skip = cfg.val_per_class
    x, labels, _ = sample(root, "val", skip + take, cfg.split_seed+1)
    ds = ImageFolder(Path(root)/"imagenette2-160"/"val")
    original, new = split_indices(torch.tensor(ds.targets), skip, take, cfg.split_seed+1)

    def digest(ids):
        names = [Path(ds.samples[i][0]).name for i in ids]
        return hashlib.sha256(json.dumps(names).encode()).hexdigest()

    if digest(original) != expected or set(original).intersection(new):
        raise ValueError("Cannot reconstruct a disjoint split from this pilot")
    photos = x.unflatten(0, (10, -1))[:, skip:].flatten(0, 1)
    targets = labels.view(10, -1)[:, skip:].flatten()
    return photos, targets, digest(new)


def eval_sets(images, size, severities):
    clean = views(images, size)
    yield "clean", clean
    for name in LEVELS:
        for severity in severities:
            yield f"{name}_{severity}", corrupt(clean, name, severity)


def summarize(hits):
    scores = {k: float(100 * np.mean(v)) for k, v in hits.items()}
    scores["degraded"] = statistics.mean(v for k, v in scores.items() if k != "clean")
    # Each bit is one prediction, in the same image order for all conditions.
    scores["correct_bits"] = {k: np.packbits(v).tobytes().hex() for k, v in hits.items()}
    return scores


def predict(model, xs, batch_size):
    logits = torch.cat([model(normalize(x.cuda())) for x in xs.split(batch_size)]).float().cpu()
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Non-finite predictions")
    return logits


def paired_views(models, sets, y, batch_size):
    """Degrade once at the larger resolution, then downsample the same observed photo."""
    small, large = sorted(models)
    hits = {mode: {} for mode in ("dense", "downsample", "fused")}
    for key, xs in sets.items():
        high = predict(models[large], xs, batch_size)
        low = predict(models[small], torch.nn.functional.interpolate(xs, size=small, mode="area"), batch_size)
        for mode, logits in zip(hits, (high, low, (high + low) * .5)):
            hits[mode][key] = (logits.argmax(1) == y).numpy()
    return {k: summarize(v) for k, v in hits.items()}


@torch.inference_mode()
def evaluate(weights, pilot, out, root="data", take=100, pairs=False):
    meta = json.loads(Path(pilot).read_text())
    cfg = Config(**meta["config"])
    bundle = torch.load(weights, map_location="cpu", weights_only=True)
    if (bundle["source"] != meta["source"] or bundle["config"] != meta["config"] or
            set(bundle["models"]) != {r["name"] for r in meta["rows"]}):
        raise ValueError("Weights do not match the supplied pilot")
    torch.set_num_threads(3)
    photos, y, val_id = holdout(root, cfg, meta["val_id"], take)
    dtype = {"torch.bfloat16": torch.bfloat16, "torch.float16": torch.float16}[meta["precision"]]
    info = dict(config=meta["config"], source=meta["source"], pilot_id=meta["val_id"],
                train_id=meta["train_id"], holdout_id=val_id, n=len(y), gpu=torch.cuda.get_device_name(),
                precision=str(dtype), torch=str(torch.__version__))
    print("Disjoint validation", val_id, len(y), flush=True)
    rows = []
    if pairs:
        if len(cfg.sizes) != 2:
            raise ValueError("Fusion needs two resolutions")
        size = max(cfg.sizes)
        sets = dict(eval_sets(photos, size, cfg.severities))
        for seed in cfg.seeds:
            for variant in ("full", "prior", "delayed", "soft"):
                models = {}
                for n in cfg.sizes:
                    model = network(cfg, n, variant)
                    model.load_state_dict(bundle["models"][f"{n}-{variant}-s{seed}"])
                    models[n] = model.cuda().eval()
                with torch.autocast("cuda", dtype=dtype):
                    modes = paired_views(models, sets, y, cfg.batch)
                for mode, scores in modes.items():
                    rows.append(dict(size=size, seed=seed, variant=variant, mode=mode, **scores))
                    print(f"{variant} {mode} clean {scores['clean']:.2f} degraded {scores['degraded']:.2f}",
                          flush=True)
                save(Path(out), dict(**info, rows=rows))
        return
    for size in cfg.sizes:
        # Reuse one CPU copy per corruption across variants, with exact pixel values.
        sets = dict(eval_sets(photos, size, cfg.severities))
        for arm in meta["rows"]:
            if arm["size"] != size:
                continue
            variant = arm["variant"]
            model = network(cfg, size, variant)
            model.load_state_dict(bundle["models"][arm["name"]])
            model.cuda().eval()
            modes = ("dense", "center", "adaptive") if variant == "prior" else ("dense",)
            for mode in modes:
                test = model if mode == "dense" else Fixation(model, mode).eval()
                hits = {}
                with torch.autocast("cuda", dtype=dtype):
                    for key, xs in sets.items():
                        logits = predict(test, xs, cfg.batch)
                        hits[key] = (logits.argmax(1) == y).numpy()
                row = dict(size=size, seed=arm["seed"], variant=variant, mode=mode, **summarize(hits))
                rows.append(row)
                save(Path(out), dict(**info, rows=rows))
                print(f"{arm['name']} {mode} clean {row['clean']:.2f} degraded {row['degraded']:.2f}", flush=True)
                del test
            del model
        del sets


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--pilot", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--root", default="data")
    parser.add_argument("--take", type=int, default=100)
    parser.add_argument("--pairs", action="store_true", help="Evaluate two-resolution logit averaging")
    evaluate(**vars(parser.parse_args()))
