"""One preselected order partition for a full retraining of the combined development model."""

import sys
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import sixfold as six

PROTOCOL = "be2e2c05"
SEED = 20270311
OUT = six.OUT.parent / PROTOCOL
equal = six.equal


def folds(g, n):
    groups, inv = np.unique(g[:n], return_inverse=True)
    assert len(groups) == 6217 and not np.intersect1d(groups, g[n:]).size
    f = np.random.default_rng(SEED).permutation(len(groups)) % 4
    equal(np.sort(np.bincount(f)), [1554, 1554, 1554, 1555])
    return f[inv]


def verify():
    from experiments.local_d15 import panel_overlap as po

    _, y, g, ids = six.b.load_manifest()
    n = len(y)
    f = folds(g, n)
    yy, gg, _, names, old, _ = po.load()
    equal(y, yy)
    equal(gg, g[:n])
    groups, first, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    equal(f[first][inv], f)
    overlaps = {}
    for name, prior in zip(names, old, strict=True):
        table = np.bincount(4 * prior + f[first], minlength=4 * (prior.max() + 1)).reshape(-1, 4)
        assert table.min() > 0
        overlaps[name] = table.tolist()
    print("Verified", len(groups), "bookings. Passengers per fold", np.bincount(f), flush=True)
    return overlaps


def run():
    verify()
    six.fit(folds, OUT, __spec__.name)


if __name__ == "__main__":
    with threadpool_limits(1 if len(sys.argv) == 1 else 3):
        if len(sys.argv) == 1:
            run()
        else:
            six.worker(int(sys.argv[1]), folds, OUT)
