"""Infer the missing fraction of a positive bill using other training orders as budget donors."""

import numpy as np
import pandas as pd
from scipy.special import betainc, expit
from online_iteration_d11 import freeze, replay
from threadpoolctl import threadpool_limits
from experiments.local_d14 import europa_position as parent
from experiments.local_d14.europa_position import PANELS, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    ART,
    FEES,
    archive,
    align,
    profiles,
    compare,
    evaluate,
    odds,
    score,
    sha256,
)

SOURCE = CACHE / "europa_position.npz"
ALPHA = np.array([[0.10] * 5, [0.50, 0.05, 0.30, 0.10, 0.05], [0.05, 0.50, 0.05, 0.30, 0.30]])
PENALTY = 8


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            p = z["chosen" if k == "mixed" else k]
            refs[k] = p
            hard &= (p[: len(y)] >= 0.5) != y
    assert hard.sum() == 758
    return x, y, g, ids, refs, hard, blocks


def inputs(x, g):
    fees = x[FEES].to_numpy(float)
    cell = profiles(x, g)[0]
    missing = np.isnan(fees)
    complete = (cell < 4) & ~missing.any(1)
    target = (cell < 4) & (missing.sum(1) == 1)
    return np.nan_to_num(fees), np.maximum(cell - 1, 0), complete, target, missing.argmax(1)


def likelihood(data, g, width=0.01, alpha=ALPHA):
    fees, home, complete, target, service = data
    adjusted = fees + 0.5 * (fees > 0)
    total = adjusted.sum(1)
    regions = []
    for origin, a in enumerate(alpha):
        q = np.flatnonzero(target & (home == origin))
        t = np.flatnonzero(complete & (home == origin))
        t = t[np.argsort(total[t], kind="stable")]
        b = total[t]
        s = total[q] - adjusted[q, service[q]]
        # The missing share under a Dirichlet allocation has a beta marginal.
        # Approximate the likelihood of the visible subtotal by an interval.
        h = np.maximum(1.0, width * s)
        lower = np.clip(1 - (s + h)[:, None] / b, 0, 1)
        upper = np.clip(1 - (s - h)[:, None] / b, 0, 1)
        u = a[service[q], None]
        w = betainc(u, a.sum() - u, upper) - betainc(u, a.sum() - u, lower)
        w[g[q, None] == g[t]] = 0.0
        regions.append((q, t, b, s, w))
    sign = np.where(np.isin(service, [1, 2]), 1.0, -1.0)
    return regions, sign


def infer(parts, pool, mode="median", amount=False):
    regions, sign = parts
    z = np.zeros(len(sign))
    for q, t, b, s, w in regions:
        v = w * pool[t] if pool is not None else w
        if mode == "mean":
            z[q] = (v * np.maximum(1 - s[:, None] / b, 0)).sum(1) / v.sum(1).clip(1.0e-15)
        elif mode == "flag":
            z[q] = 1.0
        else:
            cdf = v.cumsum(1)
            mass = cdf[:, -1]
            j = np.array([np.searchsorted(row, m / 2) for row, m in zip(cdf, mass, strict=True)])
            gap = np.maximum(b[j] - s, 0.0)
            z[q] = np.where(mass > 0, gap if amount else gap / b[j], 0.0)
    return z if amount else sign * z


def fit(parts, blocks, n, penalty=PENALTY, mode="median", roster=False):
    values, slopes = {}, {}
    for k, t, q, grad, w in blocks:
        pool = np.zeros(len(parts[1]), bool)
        pool[t] = True
        z = infer(parts, None if roster else pool, mode)
        a = z[t] @ grad / (penalty + z[t] ** 2 @ w)
        slopes.setdefault(k, []).append(float(a))
        values.setdefault(k, np.full(len(z), np.nan))[q] = a * z[q]
    return (align(values, n), values["full"][n:]), slopes


def masked(data, g, n, seed=20270107):
    fees, home, complete, _, _ = data
    rng = np.random.default_rng(seed)
    idx = rng.permutation(np.flatnonzero(complete))[:1500]
    target = np.zeros(len(g), bool)
    target[idx] = True
    service = rng.integers(0, 5, len(g))
    known = fees[np.arange(len(g)), service]
    # Keep every simulated query and its entire party out of the donor bank.
    donors = complete & ~np.isin(g, g[idx]) & (np.arange(len(g)) < n)
    hidden = fees.copy()
    hidden[idx, service[idx]] = 0.0
    parts = likelihood((hidden, home, donors, target, service), g)
    pred = infer(parts, None, amount=True)
    result = {}
    for h, k in enumerate(["Earth", "Mars", "Europa"]):
        m = target & (home == h)
        result[k] = dict(
            rows=int(m.sum()),
            actual_over_250=int((known[m] > 250).sum()),
            correct_over_250=int(((known[m] > 250) == (pred[m] > 250)).sum()),
            mae=float(abs(known[m] - pred[m]).mean().round(2)),
            zero_mae=float(known[m].mean().round(2)),
        )
    return dict(seed=seed, rows=len(idx), donors=int(donors.sum()), by_origin=result)


def pairing(x, y, g, ids, refs, blocks, shift):
    from experiments.local_d14 import selective_full as wide, service_transfer as svc

    n = len(y)
    cell = profiles(x, g)[0]
    fit_rows, scope, demo, position, amounts = parent.design(x, g)
    eu, test = parent.estimate(np.c_[demo, position, amounts / 5000], fit_rows, y, g, blocks)
    assert np.all(shift[1][scope[n:]] == 0)
    validation = {}
    for k in refs:
        p = refs[k][:n]
        assert np.all(shift[0][k][scope[:n] & np.isfinite(p)] == 0)
        d = np.where(scope[:n], eu[k] - odds(p), shift[0][k])
        ix = np.flatnonzero(np.isfinite(p))
        validation[k] = compare(y, p, d, ix)
        if k in PANELS:
            np.testing.assert_allclose(odds(p[scope[:n]]), eu[k][scope[:n]], atol=1e-9, rtol=0)

    # Sensitivity of the same two changes if the first scheduled candidate wins.
    replays = {}

    def record(tag, k, p):
        d = np.where(scope[:n], eu[k] - odds(p), shift[0][k])
        replays[tag] = compare(y, p, d, np.arange(n))

    with np.load(wide.SOURCE) as local, np.load(svc.LOCAL) as new, np.load(CACHE / "f_density.npz") as old:
        for z in (local, new, old):
            np.testing.assert_array_equal(z["ids"], ids)
        for tag, vs, _, k in wide.matched(ids, x, y, g, cell, blocks):
            b = vs["compact"]
            w = expit(odds(b) + wide.change(b, local[k][:n], cell[:n]))
            delta = odds(new[k][:n]) - odds(old[k][:n])
            record(tag, k, expit(odds(w) + svc.apply(vs["base"], w, cell[:n], delta)))
    with np.load(parent.REPEAT) as z:
        for k in ("global_pair", "blend", "payer_age"):
            record("repeat_" + k, "repeat", z[k + "_services"])
    base = refs["legacy"][n:]
    revised = expit(np.where(scope[n:], test, odds(base) + shift[1]))
    flips = (revised >= 0.5) != (base >= 0.5)
    overlap = {}
    for name in ("compact", "wide_services"):
        with np.load(ART / f"proposal_d14_{name}/prediction_packet.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            p = replay(z)
            prior = (p >= 0.5) != (base >= 0.5)
            extra = (np.where(scope[n:], test, odds(p) + shift[1]) >= 0) != (p >= 0.5)
            overlap[name] = dict(
                shared=int(sum(prior & flips)), on_top=int(sum(extra)), reversals=int(sum(prior & extra))
            )
    nearest = min(int(((revised >= 0.5) != v).sum()) for v in archive(ids[n:]).values())
    assert nearest > 0 and all(
        np.any((revised >= 0.5) != pd.read_csv(path).Transported)
        for path in ART.glob("proposal_d14_*/submission.csv")
        if path.parent.name != "proposal_d14_missing_position"
    )
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method="Apply the estimated signed missing share to incomplete positive bills and replace personal-heavy complete Europa probabilities with the probit model. These populations are disjoint.",
        validation={k: validation[k] for k in ("legacy", "alternate")},
        status="Unscheduled reserve only. Does not replace wide_services or compact.",
    )
    packet = dict(ids=ids[n:], parent=base, old=base, new=revised, weight=1.0, recipe="increment")
    name = freeze("missing_position", packet, evidence, batch="d14")
    path = ART / name / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(path).Transported, revised >= 0.5)
    return dict(
        **evidence,
        proposal=name,
        sha256=sha256(path),
        changed=int(flips.sum()),
        nearest=nearest,
        overlap=overlap,
        on_top_of_services=replays,
    )


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    data = inputs(x, g)
    target = data[3]
    parts = likelihood(data, g)
    shift, slopes = fit(parts, blocks, n)
    rows = evaluate(y, g, refs, hard, shift)
    still = hard.copy()
    for k in PANELS:
        still &= (odds(refs[k][:n]) + shift[0][k] >= 0) != y
    for k, tag in (("aligned", "fresh"), ("third", "third"), ("block", "block"), ("repeat", "repeat")):
        row = rows[k]
        row["by_fold"] = [
            compare(y, refs[k], shift[0][k], q)["net"] for key, _, q, _, _ in blocks if tag == key
        ]
        assert sum(row["by_fold"]) == row["net"]
    controls = {}
    for k, params in dict(
        roster=dict(roster=True),
        mean=dict(mode="mean"),
        flag=dict(mode="flag"),
        weaker=dict(penalty=4),
        stronger=dict(penalty=16),
    ).items():
        controls[k] = score(y, refs, fit(parts, blocks, n, **params)[0])
    for k, params in dict(
        narrow=dict(width=0.005), broad=dict(width=0.02), symmetric=dict(alpha=ALPHA * 0 + 0.1)
    ).items():
        controls[k] = score(y, refs, fit(likelihood(data, g, **params), blocks, n)[0])
    report = dict(
        method="One missing fee and positive observed spending. Use other training orders with complete bills in the same origin group as budget donors. Estimate the median missing share from beta marginal interval masses. Sign positive for food or shopping, negative for the other three. Apply a single ridge step on inner tree residuals.",
        limits="Exploratory. Allocation shapes informed by unlabeled marginal distributions, with screened thresholds, summaries and population rules. The five development panels reuse labels. Mask checks concern fee imputation only. The historical reference lacks 161 rows. Matched replays substitute local bases for the public model.",
        source_sha256=sha256(SOURCE),
        alpha=ALPHA.tolist(),
        slopes=slopes,
        rows=dict(
            train=int(target[:n].sum()),
            test=int(target[n:].sum()),
            prior_common=int(hard.sum()),
            covered=int(hard[target[:n]].sum()),
            still_wrong=int(still.sum()),
        ),
        masked=masked(data, g, n),
        validation=rows,
        score_fields=["net", "log_gain"],
        controls=controls,
        reserve=pairing(x, y, g, ids, refs, blocks, shift),
    )
    save("missing_share", ids, y, g, refs, target, shift, report, keys=PANELS)
    for k, r in rows.items():
        print(k, r.get("correct"), r["net"], r["log_gain"], r.get("by_fold"))
    print(report["rows"], report["test"], report["masked"], report["reserve"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
