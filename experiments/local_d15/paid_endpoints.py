"""Describe the reach of the paid model's two endpoints on held-out bookings."""

import json

import numpy as np
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits

from experiments.local_d15 import proper_scores as ps

cv = ps.cv
BASELINE = "4020e901"


def responses(eta, log_odds, gap):
    low, high, gate = ndtr(eta), ndtr(eta + 3 * gap[0]), expit(log_odds)
    return np.stack([low, high, gate, (1 - gate) * low + gate * high])


def panel(y, g, f, design, route):
    pay, _, _, _, rows, partial, paid = design
    plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
    out = replay(y, g, plans, route, pay, rows, partial, len(y))
    cv.equal(np.flatnonzero(np.isfinite(out).all(0)), paid)
    return out[:, paid]


def replay(y, g, plans, route, pay, rows, partial, size):
    """Fit each endpoint on the original training orders, allowing noncomplementary queries."""
    A, _, R, _, Z, V = route
    bills, space, context, service, donors = partial
    out = np.full((4, size), np.nan)
    seen = np.zeros(size, bool)
    for train, query_rows in plans:
        assert train.max() < len(y) and not np.intersect1d(g[train], g[query_rows]).size
        assert not seen[query_rows].any()
        seen[query_rows] = True
        t = np.flatnonzero(np.isin(pay, train))
        q = np.flatnonzero(np.isin(pay, query_rows))
        ask = np.isin(rows, query_rows)
        b, d, e, gap = ps.lin.coefficients(t, ps.EMPTY, route, y[pay[t]], ps.EMPTY, "separate")

        out[:, pay[q]] = responses(A[q] @ b + R[q] @ d, V[q] + Z[q] @ e, gap)
        # Integrate all four responses separately. Mean gate times mean gap is not the mixture.
        split = context.shape[1]
        lookup = V + Z[:, split:] @ e[split:]
        lower, query = bills @ b + space @ d, context @ e[:split]
        for donor, group, weights, _, cost in donors:
            select = ask[group]
            j = group[select]
            shift = 3 * b[-5:][service[j]] / 1000
            eta = lower[j, None] + shift[:, None] * cost[select]
            grid = responses(eta, query[j, None] + lookup[donor], gap)
            np.testing.assert_allclose(weights[0, select].sum(1), 1, atol=1e-12, rtol=0)
            out[:, rows[j]] = np.einsum("ijk,jk->ij", grid, weights[0, select])
    assert seen.all()
    return out


def consensus(args, f, base, sources):
    """Only called after all predictions have been computed."""
    x, y, g, ids = args
    paths = {
        "twelvefold": ps.tw.OUT / "replay.npz",
        "other_missing": ps.rb.om.OUT / "combined.npz",
    }
    for name, path in paths.items():
        sources[name] = cv.b.sha256(path)
        assert sources[name] == ps.rb.report(name)["sha256"]
    with np.load(paths["twelvefold"]) as z, np.load(paths["other_missing"]) as other:
        cv.equal(z["fold"], f)
        cv.equal(z["ids"], ids[: len(y)])
        cv.equal(other["ids"], z["ids"])
        votes = ps.ac.sm.vote_groups(z, y, g, ids, f)
        all_votes = np.vstack([*votes.values(), other["combined"], base])
    no = np.nanmax(all_votes, axis=0) < 0.5
    yes = np.nanmin(all_votes, axis=0) >= 0.5
    wrong = (no & (y == 1)) | (yes & (y == 0))
    cell = cv.at.profiles(x, g)[0][: len(y)]
    missed = no & (y == 1) & (cell < 4)
    cv.equal([len(all_votes), wrong.sum(), missed.sum()], [36, 654, 233])
    return no, missed, cell


def changes(flip, correct):
    good = int((flip & correct).sum())
    bad = int(flip.sum()) - good
    return {"flips": good + bad, "repaired": good, "broken": bad, "net": good - bad}


def run():
    args, design, original, route, names, folds, current, previous, fresh, sources = ps.inputs()
    x, y, g, _ = args
    pay, _, _, _, rows, _, paid = design
    base = current[:, paid]
    low, high, gate, mix = np.stack([panel(y, g, f, design, route) for f in folds], axis=1)
    cv.equal(mix[names.index("fresh")], fresh[paid])
    for f, ref, prev, native in zip(folds, base, previous, mix, strict=True):
        old = ps.rw.dt.ft.update_bill(x, y, g, f, pay, original)
        np.testing.assert_allclose(prev[paid] + 0.25 * (native - old[paid]), ref, atol=1e-12, rtol=0)
    floor, ceiling = (base + 0.25 * (endpoint - mix) for endpoint in (low, high))
    assert ((floor <= base + 1e-12) & (base <= ceiling + 1e-12)).all()
    assert ((base - 0.25 * mix >= -1e-12) & (base - 0.25 * mix <= 0.75 + 1e-12)).all()

    all_no, missed, cell = consensus(args, folds[names.index("twelvefold")], current, sources)
    no, target = all_no[paid], y[paid] == 1
    miss = no & target
    cv.equal(miss, missed[paid])
    partial = np.isin(paid, rows)
    planet = x.HomePlanet.iloc[paid].to_numpy(str)
    uncovered = missed & ~np.isin(np.arange(len(y)), paid)
    other = x.iloc[np.flatnonzero(uncovered & (cell < 3))]
    missing = other[["HomePlanet", "Deck", "Destination", "Age"]].isna().sum().to_dict()
    missing["multiple_charges"] = int((other[ps.lin.FEES].isna().sum(axis=1) > 1).sum())
    assert sum(missing.values()) == len(other)

    up = (base < 0.5) & (ceiling >= 0.5)
    down = (base >= 0.5) & (floor < 0.5)
    reachable = no & (ceiling.mean(0) >= 0.5)
    weight = gate.mean(0)

    def summary(mask):
        m = miss & mask
        return {
            "support": int(mask.sum()),
            "all_no": int((no & mask).sum()),
            "missed": int(m.sum()),
            "both_negative": int((m & (high.mean(0) < 0.5)).sum()),
            "both_positive": int((m & (low.mean(0) >= 0.5)).sum()),
            "split": int((m & (low.mean(0) < 0.5) & (high.mean(0) >= 0.5)).sum()),
            "mixture_negative": int((m & (mix.mean(0) < 0.5)).sum()),
            "gate_below_10pct": int((m & (weight < 0.1)).sum()),
            "never_reached": int((m & ~up.any(0)).sum()),
            "always_reached": int((m & up.all(0)).sum()),
            "force_high": changes(mask & reachable, target),
        }

    def impact(i, mask):
        return {
            "high": changes(mask & up[i], target),
            "low": changes(mask & down[i], ~target),
            "high_all_no": changes(mask & up[i] & no, target),
        }

    groups = {"all": np.ones(len(paid), bool), "complete": ~partial, "partial": partial}
    groups.update({f"{p}_{k}": v & (planet == p) for p in ("Earth", "Mars") for k, v in groups.items()})
    panels = {}
    for i, (name, f) in enumerate(zip(names, folds[:, paid], strict=True)):
        panels[name] = {
            "total": impact(i, groups["all"]),
            "folds": {str(k): impact(i, f == k) for k in np.unique(f)},
        }
    result = {
        "baseline": BASELINE,
        "sources": sources,
        "checks": "Fresh native mixture identical. All nine quarter-bill replays agree within 1e-12.",
        "limits": (
            "Descriptive only. The endpoints are model predictions, not observed states. "
            "The 36-output all_no mask ignores missing votes and is used only after prediction. "
            "Panels reuse people. Mean probabilities and consensus are not inference features."
        ),
        "interval": "base + 0.25 * ([low, high] - native mixture), positive at 0.5",
        "paid_missed": int(missed.sum()),
        "uncovered_by_profile": {
            "Earth": int((uncovered & (cell < 2)).sum()),
            "Mars": int((uncovered & (cell == 2)).sum()),
            "Europa_or_other": int((uncovered & (cell == 3)).sum()),
        },
        "uncovered_earth_mars": missing,
        "mean_probabilities": {k: summary(v) for k, v in groups.items()},
        "all_no_controls": {
            "native_high": changes(no & (high.mean(0) >= 0.5), target),
            "always_reached": changes(no & up.all(0), target),
            "reachable_gate_at_most_1pct": changes(reachable & (weight <= 0.01), target),
            "reachable_gate_above_20pct": changes(reachable & (weight > 0.2), target),
        },
        "panels": panels,
    }
    print(result["mean_probabilities"]["all"], flush=True)
    (cv.REPORT / "paid_endpoints.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
