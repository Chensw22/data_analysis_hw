"""Estimate a single neighbor effect conditional on Mars E-deck route and side."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import profile_odds as odds
from experiments.local_d15.mars_next import features, cryosleep, cv, prev, NAMES, REPEAT

PROTOCOL = "babc2955"
SEED = 3492
REPS = 2048


def shuffle_score(z, y, profile, rng):
    # Diagnostic only: keep the observed total and centered exposure within each stratum.
    scores = np.zeros((REPS + 1, z.shape[1]))
    for k in np.unique(profile):
        i = np.flatnonzero(profile == k)
        r = y[i] - np.mean(y[i])
        perm = np.broadcast_to(r, (REPS + 1, len(i))).copy()
        perm[1:] = rng.permuted(perm[1:], axis=1)
        scores += perm @ z[i]
    return dict(
        score=round(float(scores[0, 0]), 5),
        fraction=float((np.abs(scores[1:, 0]) >= abs(scores[0, 0]) - 1e-12).mean()),
        max_fraction=float((np.abs(scores[1:]).max(1) >= abs(scores[0, 0]) - 1e-12).mean()),
    )


def predict(y, g, z, rows, profile, fold, p, rng):
    out = np.tile(p, (len(NAMES), 1))
    checks = []
    for k in np.unique(fold):
        t = rows[fold[rows] != k]
        q = rows[fold[rows] == k]
        assert not np.intersect1d(g[t], g[: len(y)][fold == k]).size
        grouping = odds.pack(profile[t], y[t])
        beta = np.array([odds.estimate(v[t, None], y[t], groups=grouping)[0] for v in z.T])
        out[:, q] = expit(logit(p[q]) + beta[:, None] * z[q].T)
        checks.append(
            dict(
                train=len(t),
                held=len(q),
                beta=beta.round(6).tolist(),
                shuffle=shuffle_score(z[t], y[t], profile[t], rng),
            )
        )
    assert sum(item["held"] for item in checks) == len(rows)
    assert np.all((out > 0) & (out < 1))
    return (p, out), checks


def assess(g, y, pairs):
    stats, a = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    blocks, b = cv.up.sleep_propensity.assess(y, (g - 1) // 128, pairs, NAMES)
    for key, v in stats.items():
        v["nets"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        for metric in ("net", "log_gain"):
            v["block_" + metric] = blocks[key][metric]
        print(key, v["nets"], v["by_split_log_gain"], flush=True)
    return stats, a and b


def run():
    x, y, g, ids = cv.b.load_manifest()
    z, rows, side, _ = features(x, g)
    rows = rows[rows < len(y)]
    mask, _, profile = cryosleep.groups(x, g)
    cv.equal(rows, np.flatnonzero(mask[: len(y)]))
    yy, groups, p, names, folds, sha = prev.po.load()
    cv.equal(yy, y)
    cv.equal(groups, g[: len(y)])
    order = np.unique(groups, return_inverse=True)[1]
    rng = np.random.default_rng(SEED)
    checks = {}
    outcome = {}
    parts = []
    sequence = ("sixfold", "twelvefold", *REPEAT)
    for key in sequence:
        j = names.index(key)
        pair, checks[key] = predict(y, g, z, rows, profile, folds[j, order], p[j], rng)
        parts.append(pair)
        a = prev.contributions(pair, y, groups, side[: len(y)], x.Age.to_numpy(float)[: len(y)])
        ref, alt = pair
        delta = ((alt[0] >= 0.5) == y).astype(int) - ((ref >= 0.5) == y)
        d = np.bincount((groups - 1) // 128, weights=delta)
        a.update(
            positive_blocks=int((d > 0).sum()),
            negative_blocks=int((d < 0).sum()),
            block_min=int(d.min()),
            block_max=int(d.max()),
        )
        outcome[key] = a
        print(key, a["net"], flush=True)
    early, a = assess(groups, y, parts[:2])
    other, b = assess(groups, y, parts[2:])
    passed = (
        a
        and b
        and min(early["next"]["nets"] + early["next"]["by_split_log_gain"]) > 0
        and min(other["next"]["nets"] + other["next"]["by_split_log_gain"]) >= 0
    )
    report = dict(
        protocol=PROTOCOL,
        sources=sha,
        order=sequence,
        primary=early,
        replication=other,
        contributions=outcome,
        estimation=checks,
        seed=SEED,
        shuffles=REPS,
        advance=bool(passed),
        limits="Direction chosen on these outcomes. Training-only passenger permutations ignore within-booking dependence, do not correct prior selection and are not independent tests.",
    )
    (cv.REPORT / "mars_conditional.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
