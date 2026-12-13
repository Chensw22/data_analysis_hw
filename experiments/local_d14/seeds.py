"""Rerun both bill corrections with four new model seeds without retuning."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.bills_d14.run import study, combine, table
from experiments.local_d14.evaluate import setup, OUT, SEEDS
from experiments.challenge_d13.readout import stats


def repeat():
    s = setup()
    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    x = table(ids)
    for seed in SEEDS:
        bank = {k: np.full((len(ids), 2), np.nan) for k in ("fold", "alt")}
        for tag in views:
            q, arms = study(tag, x, s, seed)
            np.testing.assert_array_equal(q, views[tag][0])
            results = combine(arms)
            bank["alt" if tag.startswith("alt") else "fold"][q] = (
                0.6 * np.c_[results["censor_pay"], results["retail_both"]]
            )
        for prefix in anchors:
            np.testing.assert_array_equal(np.isfinite(bank[prefix][:n]).all(1), anchors[prefix][2])
        np.savez_compressed(
            OUT / f"bills_{seed}.npz",
            ids=ids[n:],
            delta=bank["fold"][n:],
            fold=bank["fold"][:n],
            alt=bank["alt"][:n],
        )
        for j, name in enumerate(("censor", "retail", "combined")):
            d = {p: a[:, j] if j < 2 else a.sum(1) for p, a in bank.items()}
            print(seed, name, stats(s, d), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        repeat()
