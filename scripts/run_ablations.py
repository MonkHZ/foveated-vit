"""Ablations and Phase 2 on CIFAR-100: what each part of the fovea does.

    python scripts/run_ablations.py                       # all, seed 1 -> runs/ablate_1
    python scripts/run_ablations.py --rep 2               # seed 2 -> runs/ablate_2
    python scripts/run_ablations.py --only late_local soft

All runs are the 38-key model (L4, radii 2/4/8) with full-resolution CLS, so
each one compares against runs/fov_<rep>/*_clsfull.json and runs/full_<rep>.
Depth is 9 (layers 0..8). Resumable like run_baseline.py; output also goes to
runs/ablate_<rep>.log.
"""
import argparse

from run_baseline import run_queue

BASE = ["--attn", "foveated", "--levels", "4", "--radii", "2", "4", "8", "--cls-view", "full"]

# name -> extra args, in run order
RUNS = {
    # Coarse-to-fine, like human viewing: periphery (gist) in early layers,
    # fovea only (detail) in the last three.
    "late_local": ["--local-layers", "6", "7", "8"],
    # The reverse order, as a control with the same number of local layers.
    "early_local": ["--local-layers", "0", "1", "2"],
    # No periphery anywhere: does the periphery help at all?
    "all_local": ["--local-layers", *map(str, range(9))],
    # Separate channels: fovea and periphery in different heads (of 3).
    "split1": ["--fovea-heads", "1"],
    "split2": ["--fovea-heads", "2"],
    # Phase 2: learned soft per-head falloff, fovea centred on the query.
    "soft": ["--falloff", "soft"],
    # Does the log(cell size) bias matter?
    "nobias": ["--no-size-bias"],
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, default=1, help="repeat number; also the seed")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--only", nargs="*", choices=list(RUNS), help="subset of runs, in this order")
    a = p.parse_args()

    out = f"runs/ablate_{a.rep}"
    names = a.only or list(RUNS)
    common = ["--epochs", str(a.epochs), "--seed", str(a.rep), "--resume", "--out", out]
    run_queue([BASE + RUNS[n] for n in names], common, f"ablate_{a.rep}.log",
              f"Ablations {names} (seed {a.rep}) done. Logs: {out}")


if __name__ == "__main__":
    main()
