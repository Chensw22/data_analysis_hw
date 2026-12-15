"""Model changes in deck along each price track with its own smoothed local density."""

import json
import numpy as np
from scipy.special import expit, ndtr
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_spacing as ds
from experiments.local_d15 import rounded_rank as rr

NAMES = ("weighted", "original", "rank", "uniform", "reversed")
PROTOCOL = "ed6322e9"


def spacing(L, odds):
    # Sorted, visible log amounts only. At equal amounts the transformed
    # spacing stays exactly zero regardless of a passenger's track weight.
    delta = np.diff(L)
    assert (delta >= 0).all()
    p = expit(odds)
    weights = np.c_[1 - p, p, np.ones(len(L))]
    weights *= len(L) / weights.sum(0)
    cdf = np.empty_like(weights)
    for i in range(0, len(L), 128):
        sl = slice(i, i + 128)
        cdf[sl] = ndtr((L[sl, None] - L) / 10.0) @ weights
    mass = 0.95 * np.diff(cdf, axis=0) + 0.05 * len(L) * delta[:, None] / np.ptp(L)
    assert (mass >= 0).all()
    smooth = np.vstack([np.full(3, np.inf), np.sqrt(mass * delta[:, None])])
    rank = np.r_[np.inf, np.sqrt(delta * np.diff(rankdata(L)))]
    weights = smooth[:, :2]
    return weights, np.r_[np.inf, delta], rank, smooth[:, 2], weights[:, ::-1]


def fields(L, u, r, y):
    order = np.argsort(L, kind="stable")
    gap = spacing(L[order], (u + r)[order])
    return order, y[order], gap, u[order], r[order]


def estimate(g, f, bank):
    order, deck, space, u, r = bank
    split = f[order]
    pred = np.full((len(NAMES), len(deck), 3), np.nan)
    for k in range(5):
        mask = split == k
        assert not np.intersect1d(g[order[mask]], g[order[~mask]]).size
        train = (order, np.where(mask, 0, deck), space, u, r)
        for j in range(len(NAMES)):
            _, pred[j, mask] = ds.fit(train, j, mask)
    np.testing.assert_allclose(pred.sum(2), 1, rtol=0, atol=1e-10)
    assert (pred > 0).all()
    return pred[:, np.argsort(order)]


def metrics(y, p):
    hit = (p.argmax(2) == y).sum(1)
    ll = np.log(p[:, np.arange(len(y)), y]).sum(1)
    brier = ((p - np.eye(3)[y]) ** 2).sum((1, 2))
    return dict(
        n=len(y),
        correct=hit.tolist(),
        log_likelihood=ll.round(5).tolist(),
        log_gain=(ll - ll[1]).round(5).tolist(),
        brier_reduction=(brier[1] - brier).round(5).tolist(),
    )


def run():
    old = json.loads((rr.REPORT / "rounded_rank.json").read_text())["stats"]
    stats = {"random": {}, "block": {}}
    labels, all_preds = [], {key: [] for key in stats}
    for h, _, g, f, L, _, u, r, y in rr.visible():
        home = rr.dp.ps.ap.HOME[h]
        bank = fields(L, u, r, y)
        labels.append(y)
        for key, split in (("random", f), ("block", (g // 128) % 5)):
            p = estimate(g, split, bank)
            all_preds[key].append(p)
            result = metrics(y, p)
            if key == "random":
                assert result["correct"][1] == old[home]["correct"][0]
                np.testing.assert_allclose(
                    result["log_likelihood"][1], old[home]["base_log"], atol=0.01, rtol=0
                )
            stats[key][home] = result
            print(key, home, result, flush=True)
    passed = True
    for key in stats:
        a = metrics(np.concatenate(labels), np.concatenate(all_preds[key], axis=1))
        stats[key]["all"] = a
        ll = a["log_likelihood"]
        passed &= a["correct"][0] > a["correct"][1] and ll[0] > max(ll[1], ll[3], ll[4])
        print(key, a, flush=True)
    report = dict(
        protocol=PROTOCOL,
        methods=NAMES,
        stats=stats,
        advance=passed,
        limits="The held field is deck, not Transported. All order locations are masked for price features, and all bill amounts remain visible.",
    )
    (rr.REPORT / "track_density.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
