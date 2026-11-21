"""README step 3: key budget sweep, foveated L4 with growing radii, 100 epochs.

    python scripts/run_sweep.py            # seed 1 -> runs/sweep_1
    python scripts/run_sweep.py --rep 2    # seed 2 -> runs/sweep_2
    python scripts/run_sweep.py --cls-view coarse   # original (pre-fix) CLS view

The 38-key (radii 2/4/8) and 256-key (full) points come from the baseline
runs, so they are not repeated here. Resumable like run_baseline.py; output
also goes to runs/sweep_<rep>[_clsfull].log. CLS sees every token by default
(--cls-view full); those runs get a _clsfull suffix, so they sit next to the
original coarse-CLS sweep without overwriting it.
"""
import argparse

from run_baseline import run_queue

# radii -> mean keys per query on the 16x16 CIFAR grid
RADII = [("3", "6", "12"),   # 61
         ("4", "8", "16"),   # 81
         ("6", "12", "24")]  # 127


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, default=1, help="repeat number; also the seed")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--cls-view", choices=["coarse", "full"], default="full")
    a = p.parse_args()

    out = f"runs/sweep_{a.rep}"
    common = ["--epochs", str(a.epochs), "--seed", str(a.rep), "--resume", "--out", out]
    runs = [["--attn", "foveated", "--levels", "4", "--radii", *r, "--cls-view", a.cls_view]
            for r in RADII]
    log = f"sweep_{a.rep}{'_clsfull' if a.cls_view == 'full' else ''}.log"
    run_queue(runs, common, log, f"Sweep {a.rep} ({a.cls_view} CLS) done. Logs: {out}")


if __name__ == "__main__":
    main()
