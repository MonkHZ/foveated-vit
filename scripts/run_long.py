"""Longer schedule with the stronger recipe: soft falloff vs full attention.

    python scripts/run_long.py                     # 300 epochs, seed 1 -> runs/recipe_1_e300
    python scripts/run_long.py --stem conv --epochs 200

With --stem auto (the default), the stem is picked from the 100-epoch recipe
runs in runs/recipe_<rep>: conv if soft_conv and full_conv average higher
final accuracy than soft and full, else the 2x2 patch embedding. The recipe
is the same as run_recipe.py. Resumable; output also goes to
runs/recipe_<rep>_e<epochs>.log.
"""
import argparse
import json
import os
import sys

from run_baseline import ROOT, run_queue
from run_recipe import CONV, RECIPE, RUNS

TAGS = {  # run name -> json file in runs/recipe_<rep> (100 epochs)
    "soft": "foveated_L4_r2.0-4.0-8.0_clsfull_soft_mx0.8_cm1_re0.25.json",
    "full": "full_mx0.8_cm1_re0.25.json",
    "soft_conv": "foveated_L4_r2.0-4.0-8.0_clsfull_soft_convstem_mx0.8_cm1_re0.25.json",
    "full_conv": "full_convstem_mx0.8_cm1_re0.25.json",
}


def final_acc(rep, name):
    path = os.path.join(ROOT, "runs", f"recipe_{rep}", TAGS[name])
    if not os.path.exists(path):
        return None
    log = json.load(open(path))["log"]
    return log[-1]["acc"] if len(log) >= 100 else None


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, default=1, help="repeat number; also the seed")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--stem", choices=["auto", "patch", "conv"], default="auto")
    a = p.parse_args()

    stem = a.stem
    if stem == "auto":
        acc = {n: final_acc(a.rep, n) for n in TAGS}
        if None in acc.values():
            sys.exit(f"--stem auto needs all four 100-epoch recipe runs finished: {acc}")
        patch = (acc["soft"] + acc["full"]) / 2
        conv = (acc["soft_conv"] + acc["full_conv"]) / 2
        stem = "conv" if conv > patch else "patch"
        print(f"stem: patch {100 * patch:.2f} vs conv {100 * conv:.2f} -> {stem}", flush=True)

    extra = CONV if stem == "conv" else []
    name = f"recipe_{a.rep}_e{a.epochs}"
    out = f"runs/{name}"
    common = RECIPE + ["--epochs", str(a.epochs), "--seed", str(a.rep), "--resume", "--out", out]
    run_queue([RUNS["soft"] + extra, RUNS["full"] + extra], common, f"{name}.log",
              f"Long runs ({a.epochs} epochs, {stem} stem, seed {a.rep}) done. Logs: {out}")


if __name__ == "__main__":
    main()
