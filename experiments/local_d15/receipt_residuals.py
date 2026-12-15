"""Nested test of two conditional receipt likelihoods on the current complete roster predictor."""

import json
import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from experiments.local_d15 import receipt_votes as rv, stage_calibration as sc
from experiments.local_d15.stage_calibration import cv

NAMES = ("joint_deltas", "sequence", "service", "full_odds", "hard")
SIZES = (3, 6, 12)


def scores(data, y, g, f, active, size):
    receipt = np.zeros((len(y), 5))
    services = np.zeros((len(y), 3))
    seen = np.zeros(len(y), int)
    for k in range(size):
        t = np.flatnonzero(f % size != k)
        q = np.flatnonzero((f % size == k) & active)
        assert not np.intersect1d(g[t], g[q]).size
        receipt[q], services[q] = rv.refit(data, y, t, q)
        seen[q] += 1
    cv.equal(seen, active.astype(int))
    assert np.isfinite(receipt).all() and np.isfinite(services).all()
    print(size, "ready", len(y), int(seen.sum()), flush=True)
    return receipt, services


def features(p, active, r, s):
    chain = r[:, 3:].mean(1)
    joint = s[:, 2]
    contrasts = np.column_stack([chain - r[:, 2], joint - s[:, 1]])
    full = np.column_stack([chain, joint]) - logit(p)[:, None]
    full[~active] = 0
    # Ratios of posterior odds cancel the prior in both contrasts.
    cv.equal(contrasts[~active], 0)
    return contrasts, full


def hard(p, active, r, s):
    first = (p >= 0.5) ^ rv.zero.apply(r, logit(p), p >= 0.5, active, np.ones(len(p), bool))
    last = first ^ (active & rv.joint.policies(s, first, abs(logit(p)))[rv.joint.RULE])
    a = np.where(last == (p >= 0.5), p, 1 - p)
    a[(a == 0.5) & ~last] = np.nextafter(0.5, 0)
    cv.equal(a >= 0.5, last)
    return a


def run():
    x, y, g, ids = cv.b.load_manifest()
    assert "Transported" not in x
    active = cv.at.profiles(x, g)[0][: len(y)] == 4
    cv.equal(active.sum(), 1777)
    f, final, _, hashes = sc.inputs(y, g, ids)
    cv.equal(((final[1:] >= 0.5) == y).sum(1), [7497, 7496])
    data = rv.designs(ids)
    assert np.all(data[-1][: len(y)][active] == 0)
    tables = [scores(data, y, g, f, active, n) for n in SIZES]
    delta, full = (
        np.stack(a)
        for a in zip(*(features(p, active, *z) for p, z in zip(final, tables, strict=True)), strict=True)
    )
    designs = [delta, delta[:, :, :1], delta[:, :, 1:], full]
    results = []
    weights = {}
    for j, size in enumerate(SIZES[1:], start=1):
        (p, soft), fits = sc.predict(y, g, f, final, designs, size)
        weights[size] = [d["weights"] for d in fits]
        all_pred = np.vstack([soft, hard(p, active, *tables[j])])
        np.testing.assert_allclose(
            all_pred[:, ~active], np.broadcast_to(p[~active], all_pred[:, ~active].shape), rtol=0, atol=1e-12
        )
        all_pred[:, ~active] = p[~active]
        results.append((p, all_pred))
    metrics, ok = cv.up.sleep_propensity.assess(y, g, results, NAMES)
    for j, name in enumerate(NAMES):
        out = metrics[name]
        d = np.stack([((v[j] >= 0.5) == y).astype(int) - ((p >= 0.5) == y) for p, v in results])
        cv.equal(d.sum(1), np.subtract(out["fixed"], out["harmed"]))
        out["correct"] = (d.sum(1) + [7497, 7496]).tolist()
        out["net_by_size"] = d.sum(1).tolist()
        out["by_fold"] = [
            np.bincount(f % n, weights=v).astype(int).tolist() for n, v in zip(SIZES[1:], d, strict=True)
        ]
        print(name, out["correct"], out["fixed"], out["harmed"])
    report = dict(
        protocol="7b7c4859",
        source=hashes,
        sizes=SIZES[1:],
        trained_partitions=sum(SIZES),
        active=int(active.sum()),
        baseline=[7497, 7496],
        primary_coefficients=weights,
        results=metrics,
        retain=bool(ok and min(metrics[NAMES[0]]["net_by_size"]) > 0),
        limits="Existing development labels and nested split families. Feature fits and calibration exclude each evaluated booking. No historical votes or leaderboard feedback. Bootstrap averages repeats before sampling orders.",
    )
    (cv.REPORT / "receipt_residuals.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
