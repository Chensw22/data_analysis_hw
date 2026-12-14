"""Fit the lower response limit and the spending response jointly on paid bookings."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import bill_ratios, booking3, child_gap, europa_position, narrow_amount
from experiments.local_d14.roster_contrasts import FEES, REPORT, profiles

STEPS = {"Earth": (0.0221, 0.11495), "Mars": (0.0939, 0.0078), "Europa": (0.125, 0.22759)}
WEIGHTS = {"main": 0.5, "linear": 0.5, "no_peaks": 0.5, "direct": 1.0, "linear_direct": 1.0}


def design(x, g, ref=None, shift=0.0):
    _, _, group, position, amount = europa_position.design(x, g)
    fees = x[FEES].to_numpy(float)
    total = fees.sum(1)
    rounded = total + 0.5 * (fees > 0).sum(1)
    groups = {}
    fields = {}
    for home, (peak, side) in STEPS.items():
        ok = x.HomePlanet.eq(home).fillna(False).to_numpy(bool) & (total > 0)
        groups[home] = ok
        d = total[ok]
        scale = np.median(d)
        x0 = amount[ok] / scale
        register = np.c_[group[ok], 0.55 * position[ok]]
        register = register[:, np.any(register != 0, axis=0)]
        base = np.c_[register, np.log(d / scale), 0.3 * (d / scale - 1)]
        # Retail and personal totals precede the five individual charges.
        basket = np.c_[
            register,
            2 * x0[:, :2],
            0.85 * x0[:, 2:],
            np.log1p(x0[:, :2] * 10),
            x0[:, :2] * scale / d[:, None],
        ]
        peak += shift
        offsets = [p + u for p in (-peak, 0.0, peak) for u in (0.0, -side, side)]
        counts = bill_ratios.counts(g, rounded, ok, offsets, ref=ref)[:, ok].reshape(3, 3, -1)

        def evidence(raw):
            lo, same, hi = np.log1p(raw)
            return np.c_[lo - same, hi - same, (lo - same) / (1 + hi)]

        primary = evidence(counts[:, 0])
        outer = evidence(counts[:, 1:].sum(1))
        ratios = np.c_[0.45 * primary, 0.25 * outer]
        fields[home] = (ok, base, basket, ratios)
    return groups, fields


def logits(theta, u, v, dual):
    a = -2 + u @ theta[: u.shape[1]]
    b = v @ theta[u.shape[1] :]
    if not dual:
        return a + b + 2, 1.0, 1.0
    # exp(logit(p))=exp(a)+exp(b)+exp(a+b) at p=1-(1-sigmoid(a))(1-sigmoid(b)).
    eta = np.logaddexp(np.logaddexp(a, b), a + b)
    return eta, np.exp(a + np.logaddexp(0, b) - eta), np.exp(b + np.logaddexp(0, a) - eta)


def loss(theta, u, v, labels, dual):
    eta, da, db = logits(theta, u, v, dual)
    resid = expit(eta) - labels
    f = np.logaddexp(0, (1 - 2 * labels) * eta).sum() + 0.5 * theta @ theta
    return f, np.r_[u.T @ (da * resid), v.T @ (db * resid)] + theta


def predict(fields, t, q, labels, alternatives=None):
    result = np.zeros((3 if alternatives is None else 4, len(q)))
    intercepts = []
    for home, (ok, base, basket, ratios) in fields.items():
        i = np.flatnonzero(ok)
        dest = ok[q]
        train = ok[t]
        a = np.searchsorted(i, t[train])
        b = np.searchsorted(i, q[dest])
        y = labels[train].astype(float)
        full = np.c_[base, ratios]
        models = [(full, True), (full, False), (base, True)]
        if alternatives is not None:
            models = [(base, True), (full, True)] + [
                (np.c_[base, other[home][-1]], True) for other in alternatives
            ]
        for row, (u, dual) in enumerate(models):
            opt = minimize(
                loss,
                np.zeros(u.shape[1] + basket.shape[1]),
                args=(u[a], basket[a], y, dual),
                method="L-BFGS-B",
                jac=True,
                options=dict(ftol=1e-11, maxiter=800),
            )
            assert opt.success, opt.message
            result[row, dest] = logits(opt.x, u[b], basket[b], dual)[0]
            if row == 0:
                intercepts.extend([-2 + 1.5 * opt.x[0], 1.5 * opt.x[u.shape[1]]])
    if alternatives is not None:
        main, limited, shifted = result[1:] - result[0]
        return [(v, np.array([])) for v in (main / 2, main, limited / 2, shifted / 2)]
    return [
        (result[j], np.array(intercepts) if k == 0 else np.array([])) for k, j in enumerate((0, 1, 2, 0, 1))
    ]


def transfer(x, y, g, ids, active, groups, fields):
    # The intervening child adjustment has zero support on these adult/teen payer rows.
    child = child_gap.fields(x, g, profiles(x, g)[0])[0]
    assert not child[active].any()
    shifted = design(x, g, shift=0.01)[1]

    def score(t, q, labels, _):
        ref = np.zeros(len(g), bool)
        ref[t] = True
        limited = design(x, g, ref=ref)[1]
        return predict(fields, t, q, labels, (limited, shifted))

    panels = narrow_amount.evaluate(
        x,
        y,
        g,
        ids,
        active,
        ("main", "full", "training_only", "shifted"),
        score,
        groups=groups,
        teacher_required=False,
        earlier=True,
    )
    for panel in panels.values():
        del panel["coefficients"]
    return dict(
        protocol="7244caa8",
        before="trappist is identical to child_gap on every eligible row. Whole-panel correct counts for this comparison refer to trappist.",
        panels=panels,
    )


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    groups, fields = design(x, g)
    active = np.logical_or.reduce(list(groups.values()))
    panels = narrow_amount.evaluate(
        x,
        y,
        g,
        ids,
        active,
        WEIGHTS,
        lambda t, q, labels, _: predict(fields, t, q, labels),
        logit_weights=WEIGHTS,
        teacher_required=False,
        groups=groups,
    )
    for panel in panels.values():
        panel["intercepts"] = [a[0] for a in panel.pop("coefficients")]
    result = dict(
        protocol="d02223d1",
        reference="59849904",
        logit_weights=WEIGHTS,
        limits="The grouped rate tables and price peaks were explored on the same orders. This is a predictive model, not evidence of two independent events.",
        intercept_order=list(groups),
        panels=panels,
    )
    result["transfer"] = transfer(x, y, g, ids, active, groups, fields)
    (REPORT / "bill_response.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
