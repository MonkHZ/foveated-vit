"""Summarize training runs: a table on stdout and two plots.

    python scripts/summarize.py                  # reads runs/**/*.json
    python scripts/summarize.py runs/main --plots outputs

Runs that differ only in --seed are grouped; accuracy is reported as
mean +- std over seeds. "final" is the last epoch's test accuracy (the number
to report), "best" is the best epoch (optimistic, for reference only).
Unfinished runs are listed with the epochs completed so far and are left out
of the plots.
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np


def load(root):
    runs = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*.json"), recursive=True)):
        try:
            with open(path) as f:
                info = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(info, dict) or "log" not in info or "args" not in info:
            continue                                  # not a train_cifar.py log
        if not info["log"]:
            continue
        a = info["args"]
        tag = info.get("tag") or os.path.splitext(os.path.basename(path))[0]
        group = re.sub(r"_s\d+$", "", tag)
        runs.append(dict(path=path, group=group, seed=a.get("seed"), epochs=a["epochs"],
                         done=info.get("done", len(info["log"]) == a["epochs"]),
                         kpq=info.get("keys_per_query"), log=info["log"]))
    return runs


def fmt(xs):
    xs = 100 * np.asarray(xs)
    return f"{xs.mean():5.2f}" + (f" +- {xs.std(ddof=1):4.2f}" if len(xs) > 1 else "        ")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", nargs="?", default="runs")
    p.add_argument("--plots", default=None, help="folder for summary PNGs (default: no plots)")
    a = p.parse_args()

    runs = load(a.root)
    if not runs:
        raise SystemExit(f"no training logs under {a.root}")

    groups = defaultdict(list)
    for r in runs:
        groups[r["group"]].append(r)

    rows = []
    for g, rs in groups.items():
        done = [r for r in rs if r["done"]]
        kpq = rs[0]["kpq"]
        sec = np.mean([e["sec"] for r in rs for e in r["log"]])
        rows.append(dict(group=g, kpq=kpq, done=done, all=rs, sec=sec))
    rows.sort(key=lambda r: (r["kpq"] if r["kpq"] is not None else 1e9, r["group"]))

    w = max(len(r["group"]) for r in rows)
    print(f"{'config':<{w}}  keys/q  seeds  final acc %      best acc %       s/epoch")
    for r in rows:
        kpq = f"{r['kpq']:6.1f}" if r["kpq"] is not None else "     ?"
        if r["done"]:
            final = fmt([x["log"][-1]["acc"] for x in r["done"]])
            best = fmt([max(e["acc"] for e in x["log"]) for x in r["done"]])
        else:
            final = best = "      -        "
        partial = [x for x in r["all"] if not x["done"]]
        note = "".join(f"  (seed {x['seed']}: {len(x['log'])}/{x['epochs']} epochs)" for x in partial)
        print(f"{r['group']:<{w}}  {kpq}  {len(r['done']):>5}  {final}  {best}  {r['sec']:7.1f}{note}")

    if a.plots:
        plot(rows, a.plots)


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out, exist_ok=True)
    done = [r for r in rows if r["done"] and r["kpq"] is not None]
    if not done:
        print("no finished runs to plot")
        return

    fig, ax = plt.subplots(figsize=(6, 4))
    for r in done:
        accs = 100 * np.array([x["log"][-1]["acc"] for x in r["done"]])
        err = accs.std(ddof=1) if len(accs) > 1 else 0.0
        ax.errorbar(r["kpq"], accs.mean(), yerr=err, fmt="o", capsize=3)
        ax.annotate(r["group"], (r["kpq"], accs.mean()), fontsize=7,
                    xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ticks = sorted({round(r["kpq"]) for r in done})
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("keys per query (mean, log scale)")
    ax.set_ylabel("final test accuracy (%)")
    ax.set_title("Accuracy vs key budget")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "acc_vs_keys.png"), dpi=150)

    fig, ax = plt.subplots(figsize=(6, 4))
    for r in done:
        curves = np.array([[e["acc"] for e in x["log"]] for x in r["done"]]) * 100
        ep = np.arange(1, curves.shape[1] + 1)
        ax.plot(ep, curves.mean(0), label=r["group"], lw=1.2)
    ax.set_xlabel("epoch")
    ax.set_ylabel("test accuracy (%)")
    ax.set_title("Test accuracy (mean over seeds)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "acc_curves.png"), dpi=150)
    print(f"wrote {out}/acc_vs_keys.png and {out}/acc_curves.png")


if __name__ == "__main__":
    main()
