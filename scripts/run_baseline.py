"""README step 1: full vs foveated on CIFAR-100, 100 epochs, run back to back.

    python scripts/run_baseline.py            # run 1, seed 1
    python scripts/run_baseline.py --rep 2    # run 2, seed 2 (runs/full_2, runs/fov_2)

Every run uses --resume, so rerunning this after a crash or reboot picks up
where it stopped and skips finished runs. A run that crashes is retried from
its checkpoint up to 3 times. Output also goes to runs/baseline_<rep>.log.
On Windows it asks the OS not to idle-sleep until it exits.
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def keep_awake(on):
    if sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0))


def run_queue(runs, common, log_name, done_msg):
    """Run train_cifar.py once per arg list in `runs`, each with `common` appended.

    Retries a failed run from its checkpoint up to 3 times; exits on giving up.
    """
    os.makedirs(os.path.join(ROOT, "runs"), exist_ok=True)
    log = open(os.path.join(ROOT, "runs", log_name), "a", buffering=1)

    def say(line):
        print(line, flush=True); log.write(line + "\n")

    keep_awake(True)
    try:
        for args in runs:
            for attempt in range(1, 4):
                say(f"\n=== {time.strftime('%Y-%m-%d %H:%M')} {' '.join(args + common)} (attempt {attempt}) ===")
                t0 = time.time()
                proc = subprocess.Popen([sys.executable, "-u", "scripts/train_cifar.py", *args, *common],
                                        cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                for line in proc.stdout:
                    say(line.rstrip())
                rc = proc.wait()
                say(f"=== exit {rc} after {(time.time() - t0) / 3600:.2f} h ===")
                if rc == 0:
                    break
            else:
                say("giving up after 3 attempts"); sys.exit(1)
        say("\n" + done_msg)
    finally:
        keep_awake(False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--rep", type=int, default=1, help="repeat number; also the seed")
    p.add_argument("--epochs", type=int, default=100)
    a = p.parse_args()

    common = ["--epochs", str(a.epochs), "--seed", str(a.rep), "--resume"]
    runs = [["--attn", "full", "--out", f"runs/full_{a.rep}"],
            ["--attn", "foveated", "--out", f"runs/fov_{a.rep}"]]
    run_queue(runs, common, f"baseline_{a.rep}.log",
              f"Baseline {a.rep} done. Logs: runs/full_{a.rep}, runs/fov_{a.rep}")


if __name__ == "__main__":
    main()
