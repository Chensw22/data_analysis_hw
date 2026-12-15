"""Average transport predictions within age intervals learned on observable fields."""

import json
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import registration_ages as reg, cabin_transfer as ct
from experiments.local_d15.full_roster import cv, sc

PROTOCOL = "ff4245c5"
NAMES = ("learned", "adults", "younger", "basic", "old", "retrained")
SEEDS = (441, 442, 443)


def data(x, g):
    assert "Transported" not in x
    tables, digest, _ = cv.up.ar.tables(x, g)
    assert tables[1].shape[1] == 19
    z = pd.get_dummies(tables[1], dummy_na=True, dtype=float)
    return z.to_numpy(float), z.columns.get_loc("Age"), digest


def train(X, labels, Q, seeds=SEEDS):
    p = []
    for seed in seeds:
        tree = CatBoostClassifier(
            depth=6,
            iterations=320,
            learning_rate=0.05,
            random_seed=seed,
            thread_count=2,
            verbose=False,
            allow_writing_files=False,
        )
        tree.fit(X, labels)
        p.append(tree.predict_proba(Q, thread_count=2)[:, 1])
    return np.mean(p, axis=0)


def fit(table, col, t, labels, q, cuts):
    age = table[:, col]
    known = np.isfinite(age)
    band = np.where(known, np.digitize(age, cuts), -1)
    freq = np.bincount(age[t[known[t]]].astype(int), minlength=80)
    pairs = band[q, None] == np.digitize(np.arange(80), cuts)
    ix, values = np.where(pairs)
    Q = table[q[ix]].copy()
    Q[:, col] = values
    scores = train(table[t], labels, np.vstack([table[q], Q]))
    raw = scores[: len(q)]
    expanded = scores[len(q) :]
    original = values == age[q[ix]]
    cv.equal(ix[original], np.flatnonzero(known[q]))
    np.testing.assert_allclose(expanded[original], raw[known[q]], atol=1.0e-12, rtol=0)

    def average(boundaries):
        k = np.digitize(values, boundaries) == np.digitize(age[q[ix]], boundaries)
        mass = freq[values] * k
        denom = np.bincount(ix, weights=mass, minlength=len(q))
        sums = np.bincount(ix, weights=mass * expanded, minlength=len(q))
        cv.equal(denom > 0, known[q])
        return np.divide(sums, denom, out=raw.copy(), where=denom > 0)

    primary = average(cuts)
    low = np.where(age[q] < 25, primary, raw)
    high = np.where(age[q] >= 25, primary, raw)
    bins = table.copy()
    bins[known, col] = band[known]
    model = train(bins[t], labels, bins[q])
    out = np.stack([raw, primary, high, low, average(reg.BASIC), average(reg.OLD), model])
    cv.equal(out[:-1, ~known[q]], np.tile(raw[~known[q]], (len(out) - 1, 1)))
    return out


def run():
    cuts = json.loads((reg.REPORT / "registration_ages.json").read_text())["selected"]
    assert cuts == [13, 18, 25]
    x, y, g, ids = cv.b.load_manifest()
    fold, final, _, hashes = sc.inputs(y, g, ids)
    X, col, digest = data(x, g)
    age = X[: len(y), col]
    cell = np.where(np.isfinite(age), np.digitize(age, cuts), 4)
    full, native = [], []
    details = {}
    for m, ref in zip([6, 12], final[1:], strict=True):
        scores = np.full((len(NAMES) + 1, len(y)), np.nan)
        for k in range(m):
            t, q = np.flatnonzero(fold % m != k), np.flatnonzero(fold % m == k)
            assert not np.intersect1d(g[t], g[q]).size
            scores[:, q] = fit(X, col, t, y[t], q, cuts)
            print(m, k, len(q), flush=True)
        assert ((scores > 0) & (scores < 1)).all()
        move = (logit(scores[1:]) - logit(scores[0])) * 0.25
        out = np.where(move == 0, ref, expit(logit(ref) + move))
        np.testing.assert_allclose(out[0] - ref, (out[1] - ref) + (out[2] - ref), atol=1.0e-13, rtol=0)
        full.append((ref, out))
        native.append((scores[0], scores[1:]))

        def by_age(tab):
            return np.stack([((tab[:, cell == i] >= 0.5) == y[cell == i]).sum(1) for i in range(5)]).tolist()

        details[m] = dict(native=by_age(scores), transfer=by_age(np.vstack([ref, out])))
        print(m, ((scores >= 0.5) == y).sum(1), ((out >= 0.5) == y).sum(1), flush=True)
    stats, ok = ct.summarize(y, g, final, full, x.TotalPaid.fillna(0).to_numpy(float)[: len(y)] > 0, NAMES)
    alt, _ = cv.up.sleep_propensity.assess(y, g, native, NAMES)
    for v in alt.values():
        v["net_by_split"] = np.subtract(v["fixed"], v["harmed"]).tolist()
    r = alt["learned"]
    passed = ok and min(r["net_by_split"] + r["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        feature_digest=digest,
        seeds=SEEDS,
        cuts=cuts,
        names=["original", *NAMES],
        age_n=np.bincount(cell).tolist(),
        age_counts=details,
        native=alt,
        stats=stats,
        advance=bool(passed),
        limits="The age partition used visible fields. Cross-validation reuses development outcomes.",
    )
    (cv.REPORT / "age_integration.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
