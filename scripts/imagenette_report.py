"""Paired analysis for imagenette_holdout. Resample photos within class, keeping
the two resolutions, models, degradations and training seeds together.

python -m scripts.imagenette_report runs/holdout-s*.json --out runs/paired.json
"""
import argparse
import json
from pathlib import Path

import numpy as np


def per_photo(row, n):
    hits = {k: np.unpackbits(np.frombuffer(bytes.fromhex(v), dtype=np.uint8), count=n)
            for k, v in row["correct_bits"].items()}
    hits["degraded"] = np.mean([v for k, v in hits.items() if k != "clean"], axis=0)
    for key, values in hits.items():
        if not np.isclose(row[key], 100 * values.mean()):
            raise ValueError(f"Inconsistent score for {key}")
    return {k: v.astype(float) * 100 for k, v in hits.items()}


def bootstrap_weights(n, repeats=5000, seed=4321):
    if n % 10:
        raise ValueError("Expected ten equal class groups")
    rng = np.random.default_rng(seed)
    count = n // 10
    weights = rng.multinomial(count, np.full(count, 1 / count), size=(repeats, 10))
    return weights.reshape(repeats, n).astype(np.float32) / n


def analyze(packs, repeats=5000, pairs=False):
    first = packs[0]
    n = first["n"]
    table = {}
    cfg = first["config"]
    sizes = sorted(cfg["sizes"])
    if len(sizes) != 2:
        raise ValueError("Use exactly two resolutions for the scale interaction")
    for data in packs:
        if any(first[k] != data[k] for k in ("source", "train_id", "pilot_id", "holdout_id",
                                             "n", "precision", "gpu", "torch")):
            raise ValueError("Mismatched evaluation runs")
        if dict(data["config"], seeds=None) != dict(cfg, seeds=None):
            raise ValueError("Training configurations differ")
        for row in data["rows"]:
            if row["seed"] not in data["config"]["seeds"]:
                raise ValueError("Unexpected seed")
            variant = row["variant"]
            if row["mode"] != "dense":
                variant += "_" + row["mode"]
            key = (variant, row["size"], row["seed"])
            if key in table:
                raise ValueError(f"Duplicate {key}")
            table[key] = per_photo(row, n)
    seeds = sorted({s for pack in packs for s in pack["config"]["seeds"]})
    if pairs:
        sizes = [max(sizes)]
        variants = [v + suffix for v in ("full", "prior", "delayed", "soft")
                    for suffix in ("", "_downsample", "_fused")]
    else:
        variants = list(cfg["variants"]) + ["prior_center", "prior_adaptive"]
    if set(table) != {(v, npx, s) for v in variants for npx in sizes for s in seeds}:
        raise ValueError("Need completed runs for each model, resolution and seed")
    scores = {}
    metrics = next(iter(table.values())).keys()
    for v in variants:
        for npx in sizes:
            for metric in metrics:
                scores[v, npx, metric] = np.stack([table[v, npx, s][metric] for s in seeds])

    def summary(v, npx):
        values = {k: scores[v, npx, k].mean(1) for k in metrics}
        return dict(model=v, size=npx, mean={k: float(a.mean()) for k, a in values.items()},
                    by_seed={k: a.tolist() for k, a in values.items()})

    comparisons = [("prior", v) for v in ("local", "full", "delayed", "hard", "soft")]
    comparisons += [(v, "full") for v in ("soft", "delayed", "prior_center", "prior_adaptive")]
    comparisons += [("prior_center", "prior"), ("prior_adaptive", "prior"),
                    ("prior_adaptive", "prior_center")]
    if pairs:
        comparisons = [(v + suffix, v + reference)
                       for v in ("full", "prior", "delayed", "soft")
                       for suffix, reference in (("_downsample", ""), ("_fused", ""), ("_fused", "_downsample"))]
        comparisons += [(v + suffix, "full" + suffix) for v in ("prior", "delayed", "soft")
                        for suffix in ("_downsample", "_fused")]
    effects, diffs = [], []
    for left, right in comparisons:
        if left not in variants or right not in variants:
            continue
        for metric in ("clean", "degraded"):
            paired = {px: scores[left, px, metric] - scores[right, px, metric] for px in sizes}
            if not pairs:
                paired["interaction"] = paired[sizes[1]] - paired[sizes[0]]
            for scale, values in paired.items():
                effects.append(dict(left=left, right=right, size=scale, metric=metric,
                                    delta_pp=float(values.mean()), by_seed_pp=values.mean(1).tolist()))
                diffs.append(values.mean(0))
    draws = bootstrap_weights(n, repeats) @ np.stack(diffs, 1).astype(np.float32)
    for effect, interval in zip(effects, np.percentile(draws, [2.5, 97.5], axis=0).T):
        effect["photo_ci95_pp"] = interval.tolist()
    return dict(n=n, seeds=seeds, sizes=sizes, holdout_id=first["holdout_id"], repeats=repeats,
                comparison="same degraded input" if pairs else "native resolution",
                rows=[summary(v, size) for size in sizes for v in variants], effects=effects)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--pairs", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = analyze([json.loads(p.read_text()) for p in args.inputs], pairs=args.pairs)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    for r in result["rows"]:
        print(f"{r['size']:3d} {r['model']:16s} {r['mean']['clean']:6.2f} {r['mean']['degraded']:6.2f}")
