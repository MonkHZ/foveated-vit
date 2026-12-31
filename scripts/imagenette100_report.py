"""Validate a metrics directory or Colab export and compare matched runs."""
import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
from statistics import mean
import zipfile

from scripts.imagenette100 import LEVELS, SEVERITIES, SPEC, VARIANTS, compare, summarize


LABELS = dict(full="Full attention", delayed="Delayed periphery", prior="Early periphery",
              soft="Soft falloff", delayed_soft="Delayed + soft", fixation="Trainable fixation")


def load_reports(archive, epoch=100, seeds=(1, 2, 3)):
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Provide distinct training seeds")
    reports = []
    levels = SEVERITIES if epoch == 100 else (3,)
    identity = None
    with ExitStack() as resources:
        root = Path(archive)
        if not root.is_dir():
            root = zipfile.Path(resources.enter_context(zipfile.ZipFile(root)))
        for seed in seeds:
            folder = root / f"seed-{seed}"
            manifest = json.loads((folder / "manifest.json").read_bytes())
            if manifest.pop("seed") != seed or manifest.get("spec") != SPEC:
                raise ValueError("Different experiment or training seed")
            if identity is not None and manifest != identity:
                raise ValueError("Different code, precision or data across seeds")
            identity = manifest
            r = json.loads((folder / f"eval-{epoch:03d}.json").read_bytes())
            if (r["seed"], r["epoch"], tuple(r["levels"]), r["images"]) != (seed, epoch, levels, 3925):
                raise ValueError("Mismatched validation conditions")
            expected = {"clean", *(f"{name}_{level}" for name in LEVELS for level in levels)}
            if set(r["scores"]) != expected:
                raise ValueError("Missing or unexpected degradation conditions")
            for row in r["scores"].values():
                if set(row) != set(VARIANTS) or any(not 0 <= v <= 100 for v in row.values()):
                    raise ValueError("Missing model or invalid accuracy")
                counts = [v * r["images"] / 100 for v in row.values()]
                if any(abs(v - round(v)) > 1e-6 for v in counts):
                    raise ValueError("Incorrect denominator for top-1 accuracy")
            recalc = summarize(r["scores"], levels)
            for name, values in recalc.items():
                for key, value in values.items():
                    if not math.isclose(r["summary"][name][key], value, abs_tol=1e-9):
                        raise ValueError("Saved summary disagrees with the per-condition data")
            r["summary"] = recalc
            reports.append(r)
    return reports


def report(reports):
    rows = compare(reports)
    first = reports[0]
    scope = "Final" if first["epoch"] == 100 and len(reports) == 3 else "Interim"
    seeds = "seed" if len(reports) == 1 else "seeds"
    lines = [f"# {scope} Imagenette results at 128 x 128", "",
             f"Epoch {first['epoch']} of 100, {seeds} {', '.join(str(r['seed']) for r in reports)}. "
             f"Each condition uses {first['images']:,} validation images. "
             f"Degraded accuracy averages {len(LEVELS) * len(first['levels'])} conditions "
             f"at severity {', '.join(map(str, first['levels']))}.", "",
             "Accuracies are top-1 percentages. Differences from full attention and the "
             "clean-to-degraded drop are in percentage points. "
             "Where shown, +/- is one sample standard deviation across seeds.", "",
             "| Model | Clean | Clean vs full | Degraded | Degraded vs full | Drop |",
             "|---|---:|---:|---:|---:|---:|"]
    def fmt(r, metric):
        sd = r[metric + "_sd"]
        return f"{r[metric]:.2f}" + (f" +/- {sd:.2f}" if sd is not None else "")
    for r in rows:
        lines.append(f"| {LABELS[r['variant']]} | {fmt(r,'clean')} | {r['clean_vs_full']:+.2f} "
                     f"| {fmt(r,'degraded')} | {r['degraded_vs_full']:+.2f} "
                     f"| {r['clean']-r['degraded']:.2f} |")
    lines += ["", "## Accuracy by degradation", "",
              "| Model | Noise | Blur | Contrast | JPEG | Pixelation | Occlusion |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append("| " + LABELS[r["variant"]] + " | " +
                     " | ".join(f"{r[k]:.2f}" for k in LEVELS) + " |")
    lines += ["", "## Paired effects in percentage points", "",
              "Positive values favor the first model. Each difference uses matching seeds.",
              "", "| Comparison | Clean | Degraded | Degraded by seed |", "|---|---:|---:|---|"]
    for left, right in [("soft","full"), ("delayed","full"), ("prior","full"),
                        ("delayed_soft","delayed"), ("delayed_soft","soft"),
                        ("fixation","prior"), ("fixation","full")]:
        def delta(key):
            return [r["summary"][left][key] - r["summary"][right][key] for r in reports]
        d = delta("degraded")
        lines.append(f"| {LABELS[left]} vs {LABELS[right]} | {mean(delta('clean')):+.2f} "
                     f"| {mean(d):+.2f} | " + ", ".join(f"{v:+.2f}" for v in d) + " |")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Directory containing seed-* folders or a Colab metrics ZIP")
    parser.add_argument("--epoch", type=int, choices=[1, 10, 50, 100], default=100)
    parser.add_argument("--seeds", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    md = report(load_reports(args.archive, args.epoch, args.seeds))
    if args.out:
        args.out.write_text(md, encoding="utf-8")
    else:
        print(md)
