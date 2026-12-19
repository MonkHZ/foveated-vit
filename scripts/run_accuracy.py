"""Accuracy improvements on CIFAR-100 (seed 1 by default).

    python scripts/run_accuracy.py                 # all runs -> runs/acc_1
    python scripts/run_accuracy.py --only moment

All runs are the 38-key model (L4, radii 2/4/8) with full-resolution CLS, so
they compare against runs/fov_1 (67.05), runs/ablate_1 (soft 68.52) and
runs/full_1 (67.66). Resumable like run_baseline.py; output also goes to
runs/acc_<rep>.log.
"""
import argparse

from run_baseline import run_queue

BASE = ["--attn", "foveated", "--levels", "4", "--radii", "2", "4", "8", "--cls-view", "full"]

# name -> extra args, in run order
RUNS = {
    # Pooled cells with a variance correction: closer to the true sum of
    # exp(q.k) over the cell than the mean key alone.
    "moment": ["--pool", "moment"],
    # The same without the variance term: rotate each key, then average.
    "rope": ["--pool", "rope"],
    # Best of the ablations (soft falloff) with moment pooling.
    "soft_moment": ["--falloff", "soft", "--pool", "moment"],
    # The two best ablations together: fovea only in layers 0-2, soft after.
    "soft_local": ["--falloff", "soft", "--local-layers", "0", "1", "2"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, default=1, help="repeat number; also the seed")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--only", nargs="*", choices=list(RUNS), help="subset of runs, in this order")
    a = p.parse_args()

    out = f"runs/acc_{a.rep}"
    names = a.only or list(RUNS)
    common = ["--epochs", str(a.epochs), "--seed", str(a.rep), "--resume", "--out", out]
    run_queue([BASE + RUNS[n] for n in names], common, f"acc_{a.rep}.log",
              f"Accuracy runs {names} (seed {a.rep}) done. Logs: {out}")


if __name__ == "__main__":
    main()
