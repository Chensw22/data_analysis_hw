"""Does age separate deck assignments beyond the raw log-bill tracks? No transport outcomes."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.local_d15 import rounded_rank as rr
from experiments.local_d15.vote_effects import bootstrap

NAMES = ("reference", "age", "separate", "all_half", "shuffled")
SEED = 20270215


def registry():
    return pd.concat(
        [
            pd.read_csv(
                rr.ROOT / "data/official" / (k + ".csv"), usecols=["PassengerId", "Destination", "Age"]
            )
            for k in ("train", "test")
        ],
        ignore_index=True,
    )


def shuffle(age, route, L, t, q, rng):
    a = age.copy()
    for rows in (t, q):
        for r in np.unique(route[rows]):
            v = rows[route[rows] == r]
            u = v[np.argsort(L[v], kind="stable")]
            for start in range(0, len(u), 20):
                i = u[start : start + 20]
                a[i] = rng.permutation(a[i])
    return a


def predict(t, q, L, y, u, r, age, perm):
    prior, cfg, w, obs = rr.fit(t, L, y, u, r)
    background = prior[y, None]

    def ask(j, m):
        v = m[:, None] * obs + (1 - m[:, None]) * background
        return rr.predict(L[t], L[j], np.r_[w[t], w[j]], v, prior, cfg)

    def grouped(marks, other):
        p = np.full((len(q), 3), np.nan)
        for j in np.unique(marks[q]):
            keep = marks[q] == j
            p[keep] = ask(q[keep], np.where(marks[t] == j, 1.0, other))
        return p

    base = ask(q, np.ones(len(t)))
    np.testing.assert_allclose(grouped(age, 1.0), base, rtol=0, atol=1e-10)
    p = np.stack(
        [base, grouped(age, 0.5), grouped(age, 0.0), ask(q, np.full(len(t), 0.5)), grouped(perm, 0.5)]
    )
    np.testing.assert_allclose(p.sum(2), 1, atol=1e-11, rtol=0)
    assert np.all((p > 0) & (p < 1))
    return p


def run():
    data = registry()
    previous = json.loads((rr.REPORT / "rounded_rank.json").read_text())["stats"]
    results = {}
    for h, i, g, f, L, _, u, r, y in rr.visible():
        raw = data.iloc[i]
        np.testing.assert_array_equal(g, raw.PassengerId.str[:4].astype(int).to_numpy())
        assert raw.notna().all().all()
        route = raw.Destination.to_numpy()
        age = np.digitize(raw.Age.to_numpy(), [18, 25])
        rng = np.random.default_rng(SEED + h)
        p = np.full((len(NAMES), len(i), 3), np.nan)
        for k in range(5):
            t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
            assert not np.intersect1d(g[t], g[q]).size
            marks = shuffle(age, route, L, t, q, rng)
            p[:, q] = predict(t, q, L, y[t], u, r, age, marks)
        home = rr.dp.ps.ap.HOME[h]
        ll = np.log(p[:, np.arange(len(i)), y])
        brier = np.square(p - np.eye(3)[y]).sum(2)
        correct = (p.argmax(2) == y).sum(1)
        old = previous[home]
        assert correct[0] == old["correct"][0]
        np.testing.assert_allclose(
            [ll[0].sum(), brier[0].sum()], [old["base_log"], old["base_brier"]], atol=1e-8, rtol=0
        )
        d = np.vstack((ll[1:] - ll[0], brier[0] - brier[1:]))
        ci = bootstrap(g, d)
        result = results[home] = dict(
            n=len(i),
            correct=correct.tolist(),
            log_gain=d[:4].sum(1).round(6).tolist(),
            brier_gain=d[4:].sum(1).round(6).tolist(),
            by_fold=np.stack([np.bincount(f, weights=a) for a in d[:4]]).round(5).tolist(),
            log_interval=ci[:4].tolist(),
            brier_interval=ci[4:].tolist(),
        )
        print(
            home,
            result["correct"],
            result["log_gain"],
            result["brier_gain"],
            result["log_interval"][0],
            flush=True,
        )
    e = results["Earth"]
    a = e["log_gain"]
    report = dict(
        protocol="6e9c1464",
        columns=NAMES,
        delta_columns=NAMES[1:],
        seed=SEED,
        results=results,
        advance=a[0] > max(0, a[2], a[3]) and e["brier_gain"][0] > 0,
        limits="Auxiliary held-order deck prediction using visible fields. No transport labels. Age comparisons follow an exploratory scan. The split by planet is fixed.",
    )
    (rr.REPORT / "age_tracks.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
