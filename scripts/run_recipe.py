"""Stronger training recipe on CIFAR-100, for full and foveated attention alike.

    python scripts/run_recipe.py                   # all runs, seed 1 -> runs/recipe_1
    python scripts/run_recipe.py --only soft full

Recipe: the original one (random crop, flip, TrivialAugment, label smoothing
0.1, AdamW, 100 epochs) plus Mixup 0.8 / CutMix 1.0 (one per batch) and
random erasing 0.25, with bf16 autocast for speed. "_conv" runs also replace
the 2x2 patch embedding with a small conv stem. Every model gets the same
recipe, so foveated vs full stays a fair comparison. Resumable like
run_baseline.py; output also goes to runs/recipe_<rep>.log.
"""
import argparse

from run_baseline import run_queue

RECIPE = ["--mixup", "0.8", "--cutmix", "1.0", "--reprob", "0.25", "--amp", "bf16"]
FOV = ["--attn", "foveated", "--levels", "4", "--radii", "2", "4", "8", "--cls-view", "full"]
CONV = ["--stem", "conv"]

# name -> model args, in run order (most informative first)
RUNS = {
    "soft": FOV + ["--falloff", "soft"],
    "full": ["--attn", "full"],
    "soft_conv": FOV + ["--falloff", "soft"] + CONV,
    "full_conv": ["--attn", "full"] + CONV,
    "fov": FOV,
    "fov_conv": FOV + CONV,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, default=1, help="repeat number; also the seed")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--only", nargs="*", choices=list(RUNS), help="subset of runs, in this order")
    a = p.parse_args()

    name = f"recipe_{a.rep}" + ("" if a.epochs == 100 else f"_e{a.epochs}")
    out = f"runs/{name}"
    names = a.only or list(RUNS)
    common = RECIPE + ["--epochs", str(a.epochs), "--seed", str(a.rep), "--resume", "--out", out]
    run_queue([RUNS[n] for n in names], common, f"{name}.log",
              f"Recipe runs {names} (seed {a.rep}) done. Logs: {out}")


if __name__ == "__main__":
    main()
