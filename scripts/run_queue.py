"""Run a list of train_cifar.py configs one after another, skipping finished ones.

    python scripts/run_queue.py scripts/queue_cifar.txt
    python scripts/run_queue.py scripts/queue_cifar.txt --dry-run   # show what would run

Each non-empty line of the queue file holds the arguments for one
train_cifar.py run (`#` starts a comment). A run whose JSON log says
"done": true is skipped; anything else is started with --resume, so an
interrupted run continues from its last checkpoint. Safe to rerun after a
crash or reboot: it picks up where it stopped. A failed run is reported and
the queue moves on to the next one.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from train_cifar import get_args, run_tag  # noqa: E402


def read_queue(path):
    jobs = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.split("#", 1)[0].strip()
            if line:
                argv = shlex.split(line)
                try:
                    a = get_args(argv)
                except SystemExit:
                    raise SystemExit(f"{path}:{n}: bad arguments: {line}")
                jobs.append((n, argv, a))
    return jobs


def status(a):
    path = os.path.join(a.out, f"{run_tag(a)}.json")
    if not os.path.exists(path):
        return "new", 0
    with open(path) as f:
        info = json.load(f)
    return ("done" if info.get("done") else "partial"), len(info.get("log", []))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("queue")
    p.add_argument("--dry-run", action="store_true")
    q = p.parse_args()

    jobs = read_queue(q.queue)
    tags = [(a.out, run_tag(a)) for _, _, a in jobs]
    dupes = {t for t in tags if tags.count(t) > 1}
    if dupes:
        raise SystemExit(f"duplicate runs in queue (same --out and tag): {sorted(dupes)}")

    failed = []
    for i, (n, argv, a) in enumerate(jobs, 1):
        st, ep = status(a)
        label = f"[{i}/{len(jobs)}] {os.path.join(a.out, run_tag(a))}"
        if st == "done":
            print(f"{label}: done, skipping")
            continue
        print(f"{label}: {'resuming at epoch ' + str(ep) if st == 'partial' else 'starting'}",
              flush=True)
        if q.dry_run:
            continue
        cmd = [sys.executable, os.path.join(HERE, "train_cifar.py"), *argv, "--resume"]
        t0 = time.time()
        rc = subprocess.call(cmd)
        mins = (time.time() - t0) / 60
        if rc:
            print(f"{label}: FAILED (exit {rc}) after {mins:.1f} min (queue line {n})", flush=True)
            failed.append(label)
        else:
            print(f"{label}: finished in {mins:.1f} min", flush=True)

    if failed:
        print("\nfailed runs:\n  " + "\n  ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
