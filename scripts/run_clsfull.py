"""Rerun the step-1 foveated model (L4, radii 2/4/8) with --cls-view full.

    python scripts/run_clsfull.py                 # seeds 1, 2, 3 in order
    python scripts/run_clsfull.py --reps 1        # seed 1 only

Each seed writes runs/fov_<seed>/foveated_L4_r2.0-4.0-8.0_clsfull.*, next to
the coarse-CLS run with the same seed, so the two pair up with full_<seed>.
Resumable like run_baseline.py; output also goes to runs/clsfull.log.
"""
import argparse

from run_baseline import run_queue


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, nargs="+", default=[1, 2, 3], help="seeds to run, in order")
    p.add_argument("--epochs", type=int, default=100)
    a = p.parse_args()

    runs = [["--attn", "foveated", "--levels", "4", "--radii", "2", "4", "8", "--cls-view", "full",
             "--seed", str(s), "--out", f"runs/fov_{s}"] for s in a.reps]
    run_queue(runs, ["--epochs", str(a.epochs), "--resume"], "clsfull.log",
              f"CLS-full reruns done for seeds {a.reps}")


if __name__ == "__main__":
    main()
