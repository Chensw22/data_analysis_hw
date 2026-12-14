"""Fit a common mixture of historical reference fares and prices implied by other orders."""

import json
import numpy as np
import pandas as pd
from scipy.sparse import diags, hstack
from threadpoolctl import threadpool_limits
from experiments.local_d14 import peer_prices as pp
from experiments.local_d14.roster_contrasts import ROOT, FEES
from experiments.local_d15.child_sleep import REPORT

pt, ap = pp.pt, pp.ap
NAMES = ("reference", "joint", "fixed", "include_self")
PROTOCOL = "b574c036"


def roster():
    cols = ["PassengerId", "HomePlanet", "Cabin", "Age", "Destination", *FEES]
    frame = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=cols) for part in ("train", "test")],
        ignore_index=True,
    )
    ids = frame.pop("PassengerId")
    g = ids.str[:4].astype(int).to_numpy()
    frame[["Deck", "CabinNumber", "Side"]] = frame.pop("Cabin").str.split("/", expand=True)
    frame["CabinNumber"] = pd.to_numeric(frame.CabinNumber)
    frame["TotalPaid"] = frame[FEES].sum(axis=1, min_count=5)
    for key in ("HomePlanet", "Deck", "Destination", "Side"):
        frame[key] = frame[key].astype("string")
    assert "Transported" not in frame
    return frame, g, ids.to_numpy(str)


def with_self(z, w, peak):
    sd = np.sqrt(2 * w * w + 0.15**2)
    basis = pp.kernels(np.arange(len(z)), z, w, peak)
    return [
        m + diags(np.exp(-0.5 * (d / sd) ** 2) / (np.sqrt(2 * np.pi) * sd))
        for m, d in zip(basis, (-peak, 0, peak), strict=True)
    ]


def design(t, K, peer, prior, rate):
    low, same, high = peer
    n = len(t)
    weights = np.r_[0.5 * prior[:-1], 0.1, np.full(n, 0.45 * (1 - rate) / n), np.full(n, 0.45 * rate / n)]
    assert abs(weights.sum() - 1.0) < 1e-11
    mats = [
        hstack([m, a[:, t], b[:, t]], format="csr") for m, a, b in [(K[0], same, high), (K[1], low, same)]
    ]
    return mats, weights


def fit(mats, prior, t, groups, mode):
    """EM with rejected draws for the missing mass of excluded donor bookings."""
    low, high = (m[t] for m in mats)
    n = len(t)
    _, idx, count = np.unique(groups[t], return_inverse=True, return_counts=True)
    same = np.tile(idx, 2)
    theta = prior.copy()
    mix = 0.2
    last = -np.inf
    for _ in range(80):
        a = low @ theta
        b = high @ theta
        avg = (1 - mix) * a + mix * b
        rejected = np.zeros_like(theta)
        if mode != "include_self":
            src = theta[-2 * n :]
            own = np.bincount(same, weights=src)
            assert (own < 1).all()
            rejected[-2 * n :] = src * (count / (1 - own))[same]
            norm = count @ np.log1p(-own)
        else:
            norm = 0.0
        ll = np.log(avg).sum() - norm + 100 * (prior @ np.log(theta)) + 2 * np.log(mix) + 8 * np.log1p(-mix)
        assert ll >= last - 1e-7, (last, ll)
        last = ll
        if mode != "fixed":
            counts = theta * (low.T @ ((1 - mix) / avg) + high.T @ (mix / avg))
            np.testing.assert_allclose(counts.sum(), n, rtol=1e-10)
            theta = counts + rejected + 100 * prior
            theta /= theta.sum()
        mix = (2 + mix * (b @ (1 / avg))) / (10 + n)
    return theta, mix


def estimate(x, g):
    table = pt.port_lattice.counts()
    order, inv = np.unique(g, return_inverse=True)
    folds = (np.random.default_rng(pt.SEED).permutation(len(order)) % 4)[inv]
    reference = json.loads((pp.REPORT / "peer_prices.json").read_text())["by_fold_log_density"]
    ratios = np.full((len(NAMES), len(g)), np.nan)
    details = {}
    for h, i, L, sd, a, r, _ in ap.inputs(x, g):
        groups = g[i]
        z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        peak = ap.PEAK[h]
        support, prior = pt.catalog(h, table, "paired")
        K = pt.densities(z, np.hypot(sd, 0.15), peak, support, prior)
        B = pp.kernels(groups, z, sd, peak)
        self_bank = with_self(z, sd, peak)
        rate = (0.1, 0.05, 0.2)[h]
        ll = np.empty((4, 4))
        modes = []
        for k in range(4):
            mask = folds[i] != k
            t, q = np.flatnonzero(mask), np.flatnonzero(~mask)
            assert np.intersect1d(groups[t], groups[q]).size == 0
            theta, mix = pt.fit(K, prior, t)
            cat = np.stack([m @ theta for m in K])
            both = pp.densities(groups, z, peak, B, cat, mix, mask, 0.5)[:, q]
            predictions = [(both, mix)]
            for mode in NAMES[1:]:
                mats, weights = design(t, K, self_bank if mode == "include_self" else B, prior, rate)
                w, rho = fit(mats, weights, t, groups, mode)
                predictions.append((np.stack([m[q] @ w for m in mats]), rho))
                if mode == "joint":
                    modes.append(
                        dict(
                            high=round(float(rho), 6),
                            broad=round(float(w[len(prior) - 1]), 6),
                            empirical=round(float(w[len(prior) :].sum()), 6),
                        )
                    )
            for j, (m, rho) in enumerate(predictions):
                ll[j, k] = np.log((1 - rho) * m[0] + rho * m[1]).sum()
                ratios[j, i[q]] = np.log(m[1] / m[0])
        name = ap.HOME[h]
        np.testing.assert_array_equal(ll[0].round(4), reference[name]["combined"])
        delta = ll - ll[0]
        details[name] = dict(
            n=len(i), log_density=ll.round(5).tolist(), net=delta.sum(1).round(5).tolist(), mix=modes
        )
        print(name, delta.sum(1).round(4), flush=True)
    assert (np.isfinite(ratios).sum(1) == 6456).all()
    return ratios, details


def run():
    x, g, ids = roster()
    ratios, info = estimate(x, g)
    gains = np.array([r["net"] for r in info.values()])
    passed = gains[:, 1].sum() > 0 and (gains[:, 1] > 0).sum() >= 2
    summary = dict(
        protocol=PROTOCOL,
        methods=NAMES,
        details=info,
        gains=gains.sum(0).round(5).tolist(),
        advance=bool(passed),
        limits="Price data, age, route, home and grouping are observable. Each reference bank excludes all evaluated orders. Selection reused the visible roster.",
    )
    if passed:
        path = ROOT / "artifacts/local_d15" / PROTOCOL
        path.mkdir(exist_ok=True)
        np.savez_compressed(path / "ratio.npz", ids=ids, group=g, ratios=ratios)
    (REPORT / "joint_fares.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary["gains"], passed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
