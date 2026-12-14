"""Fit the full booking stack on both halves of each previously held-out sixth."""

import sys
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import sixfold

PROTOCOL = "439fc932"
OUT = sixfold.OUT.parent / PROTOCOL


def folds(g, n):
    groups, inv = np.unique(g[:n], return_inverse=True)
    f = (np.random.default_rng(sixfold.SEED).permutation(len(groups)) % 12)[inv]
    sixfold.equal(f % 6, sixfold.folds(g, n))
    assert not np.intersect1d(g[:n], g[n:]).size
    return f


if __name__ == "__main__":
    with threadpool_limits(1 if len(sys.argv) == 1 else 3):
        if len(sys.argv) == 1:
            sixfold.fit(folds, OUT, __spec__.name)
        else:
            sixfold.worker(int(sys.argv[1]), folds, OUT)
