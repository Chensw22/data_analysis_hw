"""Predict temporarily hidden deck assignments with uncertainty in rounded bill ranks."""

import json
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_process as dp
from experiments.local_d14.roster_contrasts import ROOT, FEES
from experiments.local_d15.child_sleep import REPORT

SEED = 20270214
NAMES = ("fixed", "own17", "own33", "median", "shuffled", "all32", "all64")


def visible(*, with_offsets=False):
    fields = ["PassengerId", "HomePlanet", "Age", "Destination", "Cabin", *FEES]
    x = pd.concat(
        [pd.read_csv(ROOT / "data/official" / f"{part}.csv", usecols=fields) for part in ("train", "test")],
        ignore_index=True,
    )
    g = x.pop("PassengerId").str[:4].astype(int).to_numpy()
    x[["Deck", "CabinNumber", "Side"]] = x.pop("Cabin").str.split("/", expand=True)
    x["CabinNumber"] = pd.to_numeric(x["CabinNumber"])
    for field in ["HomePlanet", "Deck", "Destination", "Side"]:
        x[field] = x[field].astype("string")
    x["TotalPaid"] = x[FEES].sum(axis=1, min_count=5)
    registered = x.Deck.notna().to_numpy() & x.HomePlanet.isin(["Earth", "Mars"]).to_numpy()
    deck = x.Deck.fillna("?").to_numpy()
    # Remove the entire party's location before building *any* price evidence.
    covered = np.isin(g, g[registered])
    x.loc[covered, ["Deck", "CabinNumber", "Side"]] = pd.NA
    assert x.loc[covered, ["Deck", "CabinNumber", "Side"]].isna().all().all()
    assert "Transported" not in x
    ratio = dp.ps.peer_prices.features(x, g)[0][0]
    grp, inv = np.unique(g, return_inverse=True)
    split = (np.random.default_rng(SEED).permutation(len(grp)) % 5)[inv]
    for h, i, L, sd, a, r, _ in dp.ps.ap.inputs(x, g):
        if h > 1:
            continue
        ok = registered[i]
        idx = i[ok]
        types, y = np.unique(deck[idx], return_inverse=True)
        assert "".join(types) == ("EFG", "DEF")[h] and len(idx) == (3580, 1218)[h]
        assert np.isfinite(ratio[idx]).all()
        fields = (
            h,
            idx,
            g[idx],
            split[idx],
            L[ok],
            sd[ok],
            np.full(len(idx), logit((0.1, 0.05)[h])),
            ratio[idx],
            y,
        )
        if with_offsets:
            offset = dp.ps.ap.AGE[h, a[ok]] + dp.ps.ap.ROUTE[h, r[ok]]
            yield (*fields, offset)
        else:
            yield fields


def fit(t, L, y, u, r):
    prior = np.bincount(y, minlength=3) / len(t)
    assert (prior > 0).all()
    seq = dp.sq.sequence(np.zeros(len(t)), L[t])
    bank = t, prior, np.eye(3)[y], [seq]
    cfg = dp.calibrate([bank], (None, None, u, r))[0]
    w = expit(cfg["bias"] + u + cfg["scale"] * r)
    obs = (1 - cfg["error"]) * np.eye(3)[y] + cfg["error"] * prior[y, None]
    return prior, cfg, w, obs


def tracks(known, ask, mix, obs, prior, cfg):
    # Silent points may be inserted at all quadrature nodes at once. The transition
    # kernel composes exactly when a gap is split at a point with no observation.
    level = np.r_[known, ask.ravel()]
    order = np.argsort(level, kind="stable")
    keep = np.r_[0.0, np.exp(-np.diff(level[order]) / cfg["width"])]
    emit = np.ones((len(level), 3, 3))
    emit[: len(known)] = (1 - mix[: len(known), None, None]) * obs[:, :, None] + mix[
        : len(known), None, None
    ] * obs[:, None, :]
    emit = emit[order]
    left = dp.scan(emit, keep, prior)
    right = dp.scan(emit[::-1], np.r_[0.0, keep[:0:-1]], prior)[::-1]
    ix = np.argsort(order)[len(known) :]
    both = left[ix] * right[ix] / np.outer(prior, prior)
    both /= both.sum((1, 2), keepdims=True)
    return both.sum(2), both.sum(1)


def predict(known, ask, mix, obs, prior, cfg):
    low, high = tracks(known, ask, mix, obs, prior, cfg)
    w = np.repeat(mix[len(known) :], ask.size // len(ask))[:, None]
    state = (1 - w) * low + w * high
    prob = cfg["error"] * prior + (1 - cfg["error"]) * state
    return prob.reshape(*ask.shape, 3)


def trial(t, q, L, y, u, r, sd, perm, jitter):
    prior, cfg, weight, obs = fit(t, L, y, u, r)
    mix = np.r_[weight[t], weight[q]]

    def forecast(ask, known=L[t]):
        return predict(known, ask, mix, obs, prior, cfg)

    base = forecast(L[q])
    # Verify that omitting a silent observation is equivalent to a zero-noise copy.
    node, weight17 = hermgauss(17)
    weight17 = weight17 / np.sqrt(np.pi)

    def smooth(width, n=17):
        a, b = (node, weight17) if n == 17 else hermgauss(n)
        p = forecast(L[q, None] + np.sqrt(2) * width * a)
        np.testing.assert_allclose(p[:, n // 2], base, rtol=0, atol=5e-11)
        return np.einsum("ijk,j->ik", p, b / b.sum())

    changed = np.stack([forecast(L[q] + e[q], L[t] + e[t]) for e in jitter])
    out = np.stack(
        [
            base,
            smooth(sd[q, None]),
            smooth(sd[q, None], 33),
            smooth(np.median(sd)),
            smooth(perm[q, None]),
            changed[:32].mean(0),
            changed.mean(0),
        ]
    )
    np.testing.assert_allclose(out.sum(-1), 1, atol=1e-11, rtol=0)
    assert ((out > 0) & (out < 1)).all()
    return out, cfg


def summary(g, y, p):
    idx = np.arange(len(y))
    ll = np.log(p[:, idx, y])
    brier = ((p - np.eye(3)[y]) ** 2).sum(-1)
    delta = np.stack([ll - ll[0], brier[0] - brier])
    hit = (p.argmax(2) == y).sum(1)
    _, group = np.unique(g, return_inverse=True)
    part = np.stack([np.bincount(group, weights=v) for v in delta[:, 1:].reshape(-1, len(y))]).T
    rng = np.random.default_rng(SEED + 10)
    draws = np.stack(
        [rng.multinomial(len(part), np.full(len(part), 1.0 / len(part)), size=100) @ part for _ in range(20)]
    )
    ci = np.quantile(draws, [0.025, 0.975], axis=(0, 1)).reshape(2, 2, len(p) - 1)
    return dict(
        n=len(y),
        correct=hit.tolist(),
        base_log=float(ll[0].sum()),
        base_brier=float(brier[0].sum()),
        gains=delta.sum(2).round(6).tolist(),
        intervals_excluding_base=ci.round(6).tolist(),
        mean_abs_delta=np.abs(p - p[0]).mean((1, 2)).round(7).tolist(),
        mean_abs_17_33=round(float(abs(p[1] - p[2]).mean()), 8),
        mean_abs_32_64=round(float(abs(p[-2] - p[-1]).mean()), 8),
    )


def run():
    stats = {}
    totals = []
    for h, _, g, split, L, sd, u, r, y in visible():
        rng = np.random.default_rng(SEED + h + 1)
        swapped = rng.permutation(sd)
        noise = rng.normal(size=(32, len(g))) * sd
        jitter = np.stack([noise, -noise], axis=1).reshape(64, len(g))
        p = np.full((len(NAMES), len(g), 3), np.nan)
        for k in range(5):
            t, q = np.flatnonzero(split != k), np.flatnonzero(split == k)
            assert not np.intersect1d(g[t], g[q]).size
            p[:, q], cfg = trial(t, q, L, y[t], u, r, sd, swapped, jitter)
            print(h, k, len(q), round(cfg["width"], 3), flush=True)
        assert np.isfinite(p).all()
        home = dp.ps.ap.HOME[h]
        stats[home] = summary(g, y, p)
        totals.append((g, y, p))
        print(home, stats[home]["gains"], flush=True)
    stats["all"] = summary(
        np.hstack([a for a, b, c in totals]),
        np.hstack([b for a, b, c in totals]),
        np.concatenate([c for a, b, c in totals], axis=1),
    )
    passed = (
        all(all(v > 0 for v in stats[tag]["gains"][0][1:3]) for tag in stats)
        and min(stats["all"]["gains"][1][1:3]) > 0
    )
    result = dict(
        protocol="9a37cf80",
        seed=SEED,
        methods=NAMES,
        metrics=["log_gain", "brier_reduction"],
        stats=stats,
        advance=passed,
        limits="Auxiliary deck recovery only. No Transported data. The all-passenger perturbation averages predictions without likelihood weighting.",
    )
    print(stats["all"], passed, flush=True)
    (REPORT / "rounded_rank.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
