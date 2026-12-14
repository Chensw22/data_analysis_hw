"""Does disagreement with an age-specific price improve the outcome model?"""

import json
import numpy as np
from scipy.special import expit, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import age_offsets as ao, fare_transfer as ft
from experiments.local_d15.support_scale import lin, tw, cv

PROTOCOL = "c4b19828"
NAMES = ("response", "gate", "both", "reflected")


def designs(x, g, ids, pay, arrays):
    original = ft.rates(g, ids, ao)
    report = json.loads((cv.REPORT / "age_offsets.json").read_text())
    tab = ao.pt.port_lattice.counts()
    orders, idx = np.unique(g, return_inverse=True)
    f = (np.random.default_rng(ao.pt.SEED).permutation(len(orders)) % 4)[idx]
    cols = np.full_like(original, np.nan)
    groups = {}
    for h, i, L, sd, a, r, _ in ao.ap.inputs(x, g):
        if h == 2:
            continue
        z = L - ao.ap.AGE[h, a] - ao.ap.ROUTE[h, r]
        ratio, ll, diag, change = ao.planet(h, g[i], z, sd, a, f[i], tab)
        home = ao.ap.HOME[h]
        ft.equal(original[:, i], ratio)
        previous = report["details"][home]
        assert diag["fits"] == previous["fits"]
        np.testing.assert_allclose(ll, previous["log_density"], atol=5.1e-9, rtol=0)
        assert (abs(change) <= 1).all()
        cols[:, i] = change
        groups[home] = dict(count=len(i), over_half=(change > 0.5).sum(1).tolist())
    act, control = 0.5 * cols[:, pay]
    assert np.isfinite(act + control).all()
    A, B, R, S, Z, v = arrays

    def version(extra, outcome, gate):
        charged = np.c_[A[:, :-5], extra, A[:, -5:]] if outcome else A
        price = np.c_[Z, extra] if gate else Z
        return charged, B, R, S, price, v

    return [
        arrays,
        version(act, True, False),
        version(act, False, True),
        version(act, True, True),
        version(control, True, False),
    ], groups


def panel(y, g, pay, versions, f, base, ref_bill):
    blank = np.empty(0, int)
    loc = np.flatnonzero(pay < len(y))
    measured = pay[loc]
    membership = f[measured]
    estimate = np.full((len(versions), len(loc)), np.nan)
    coeff = []
    for k in np.unique(f):
        t, q = loc[membership != k], loc[membership == k]
        assert not np.intersect1d(g[pay[t]], g[: len(y)][f == k]).size
        for j, parts in enumerate(versions):
            b, d, e, gap = lin.coefficients(t, blank, parts, y[pay[t]], blank, "separate")
            A, _, R, _, Z, v = parts
            lo = A[q] @ b + R[q] @ d
            high = expit(v[q] + Z[q] @ e)
            estimate[j, membership == k] = (1 - high) * ndtr(lo) + high * ndtr(lo + 3 * gap[0])
            if j == 1:
                coeff.append(float(0.5 * b[-6]))
    np.testing.assert_allclose(estimate[0], ref_bill[measured], atol=1e-10, rtol=0)
    out = np.tile(base, (len(NAMES), 1))
    out[:, measured] += 0.25 * (estimate[1:] - estimate[0])
    assert ((out > 0) & (out < 1)).all() and len(measured) == 3200
    print(len(coeff), np.round(coeff, 3), ((out >= 0.5) == y).sum(1), flush=True)
    return (base, out), coeff


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    path = tw.OUT / "replay.npz"
    assert cv.b.sha256(path) == json.loads((cv.REPORT / "twelvefold.json").read_text())["sha256"]
    fold = tw.folds(g, n)
    with np.load(path) as z:
        ft.equal(z["ids"], ids[:n])
        ft.equal(z["fold"], fold)
        old = [z["previous"][-1], z["combined"]]
        bills = z["bill_estimate"]
    pay, _, arrays = lin.design(x, g, ids)
    variants, counts = designs(x, g, ids, pay, arrays)
    panels = []
    coefs = []
    for count, base in zip((6, 12), old, strict=True):
        f = fold % count
        ref = ft.update_bill(x, y, g, f, pay, arrays) if count == 6 else bills
        pair, beta = panel(y, g, pay, variants, f, base, ref)
        panels.append(pair)
        coefs.append(beta)
    stats, ok = cv.up.sleep_propensity.assess(y, g, panels, NAMES)
    right = (np.stack(old) >= 0.5) == y
    for j, name in enumerate(NAMES):
        hit = np.stack([(p[j] >= 0.5) == y for _, p in panels])
        stats[name].update(
            correct=hit.sum(1).tolist(),
            fixed_shared_error=hit[:, ~right.any(0)].sum(1).tolist(),
            lost_shared_correct=(~hit[:, right.all(0)]).sum(1).tolist(),
        )
    main = stats["response"]
    passed = (
        ok
        and np.all(main["correct"] > right.sum(1))
        and min(main["by_split_log_gain"]) > 0
        and all(main[k][0] > stats["reflected"][k][0] for k in ("net", "log_gain"))
    )
    result = dict(
        protocol=PROTOCOL,
        panels=[6, 12],
        order=["mean", "lower", "upper"],
        reference=right.sum(1).tolist(),
        evidence=counts,
        coefficients=coefs,
        stats=stats,
        advance=bool(passed),
        limits="Age-offset inference uses visible data. These nested panels share the same development outcomes. Only 3200 complete charged records enter supervised updates.",
    )
    print(main, passed)
    (cv.REPORT / "age_mismatch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
