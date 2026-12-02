"""Score orderings against ground truth.

Usage: python tools/evaluate.py TESTS_DIR [CMD...]

For every <name>.truth in TESTS_DIR, runs CMD (default: python order.py) on
TESTS_DIR/<name> and reports:
  adj   share of true neighbour pairs that are neighbours in the output
  tau   Kendall tau between output and true order (1 = perfect, -1 = reversed)
  dir   whether the output runs forwards
"""
import os
import subprocess
import sys
import time

import numpy as np


def kendall_tau(pos):
    """pos[i] = true index of the frame printed at position i."""
    pos = np.asarray(pos)
    n = len(pos)
    s = 0
    for i in range(n - 1):
        s += np.sign(pos[i + 1:] - pos[i]).sum()
    return s / (n * (n - 1) / 2)


def score(truth, out):
    assert sorted(truth) == sorted(out), "output is not a permutation of the frames"
    idx = {name: i for i, name in enumerate(truth)}
    pos = [idx[name] for name in out]
    adj = sum(abs(a - b) == 1 for a, b in zip(pos, pos[1:])) / (len(pos) - 1)
    return adj, kendall_tau(pos)


def main():
    tests = sys.argv[1]
    cmd = sys.argv[2:] or [sys.executable, os.path.join(os.path.dirname(__file__), "..", "order.py")]
    rows = []
    for f in sorted(os.listdir(tests)):
        if not f.endswith(".truth"):
            continue
        name = f[:-6]
        truth = open(os.path.join(tests, f)).read().split()
        t0 = time.time()
        res = subprocess.run(cmd + [os.path.join(tests, name)], capture_output=True, text=True)
        dt = time.time() - t0
        if res.returncode:
            print(name, "FAILED\n", res.stderr)
            continue
        adj, tau = score(truth, res.stdout.split())
        rows.append((adj, abs(tau), tau > 0))
        print(f"{name:12s} n={len(truth):4d} adj={adj:.3f} tau={tau:+.3f} "
              f"dir={'fwd' if tau > 0 else 'REV'} {dt:.1f}s")
    if rows:
        a = np.array(rows, dtype=float)
        print(f"{'MEAN':12s}        adj={a[:, 0].mean():.3f} |tau|={a[:, 1].mean():.3f} "
              f"forward={int(a[:, 2].sum())}/{len(rows)}")


if __name__ == "__main__":
    main()
