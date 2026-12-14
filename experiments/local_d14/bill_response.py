"""Fit the lower response limit and the spending response jointly on paid bookings."""

import json

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    binary_vote,
    booking3_eval,
    cabin_exposure,
    extra_transfer,
    late_stable,
    submit_replay,
    bill_ratios,
    booking3,
    child_gap,
    europa_position,
    narrow_amount,
)
from experiments.local_d14.roster_contrasts import FEES, REPORT, odds, profiles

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


def predict(fields, t, q, labels, alternatives=None, *, dual_only=False):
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
        if dual_only:
            models = [(full, True), (base, True)]
        elif alternatives is not None:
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
    if dual_only:
        return result[:2]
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


def pair_delta(fields, t, q, labels):
    """Compare both fits on exactly the same training orders."""
    eta, baseline = predict(fields, t, q, labels, dual_only=True)
    return 0.5 * (eta - baseline), eta


def verify_votes(x, y, g, ids, fields, transfer):
    checks = dict(protocol="856997b5", panels={})
    for key in (*extra_transfer.KEYS, "matched", "test"):
        data = {}
        if key == "aligned":
            f, raw, _, refs = extra_transfer.source(key, x, y, g, ids)
            more = {
                k: v
                for k, _, v in binary_vote.arms(key, None, g, y, ids, f, raw, refs)
                if k in ("tabicl", "committee")
            }
        for j, (t, q, parents, stages, inner) in enumerate(cabin_exposure.sources(key, x, y, g, ids)):
            assert not np.intersect1d(g[t], g[q]).size
            if key == "aligned":
                parents.update({k: v[q] for k, v in more.items()})
            d, eta = pair_delta(fields, t, q, y[t])
            sub = []
            for opt in (dict(seed=submit_replay.SEED), dict(macro=True)):
                f = booking3.partition(g[t], len(t), **opt)
                for h in range(3):
                    a = t[f != h]
                    sub.append(pair_delta(fields, a, q, y[a])[0])
            for name, parent in parents.items():
                b = extra_transfer.decisions(np.zeros(len(q), int), stages, inner, parent)[0]
                lock = (b >= 0.5) != (parent >= 0.5)
                if key == "test":
                    order, official = late_stable.scored()
                    np.testing.assert_array_equal(ids[q], order)
                    np.testing.assert_allclose(b, official, atol=1e-12, rtol=0)
                    assert lock.sum() == 24
                step = np.where(lock, 0, d)
                vote = odds(b) + step >= 0
                support = ((odds(b) + np.array(sub) >= 0) == vote).sum(0)
                data.setdefault(name, []).append(
                    (q, np.full(len(q), j), b, step, support, (eta >= 0) == vote, (stages[-1] >= 0.5) == vote)
                )
        panel = checks["panels"][key] = {}
        for name, values in data.items():
            idx, f, b, d, count, direct, food = map(np.concatenate, zip(*values, strict=True))
            assert len(idx) == len(np.unique(idx)) == {"matched": 8532, "test": 4277}.get(key, len(y))
            p = expit(odds(b) + d)
            change = (p >= 0.5) != (b >= 0.5)
            rec = panel[name] = dict(
                changes=int(change.sum()),
                up=int(np.sum(change & (p >= 0.5))),
                support=np.bincount(count[change], minlength=7).tolist(),
            )
            if key != "test":
                stats = booking3_eval.summary(y[idx], g[idx], f, b, p)
                rec.update({k: stats[k] for k in ["net", "fixed", "harmed", "by_fold", "log_gain"]})
                rec["interval"] = stats["orders"]["interval"]
                if key == "matched":
                    old = transfer[key][name]["main"]
                    assert all(old[k] == rec[k] for k in ("net", "fixed", "harmed", "by_fold", "log_gain"))
            else:
                assert rec["changes"] == transfer[key]["main"]["main"]["changes"] == 17
            for tag, mask in dict(direct=direct, food=food, stable=count >= 4).items():
                use = change & mask
                rec[tag] = dict(changes=int(use.sum()))
                if key != "test":
                    rec[tag]["fixed"] = int(np.sum((p[use] >= 0.5) == y[idx[use]]))
            print(key, name, rec, flush=True)
    return checks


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
    result["votes"] = verify_votes(x, y, g, ids, fields, result["transfer"]["panels"])
    (REPORT / "bill_response.json").write_text(json.dumps(result, indent=2) + "\n")


def export():
    from experiments.local_d14.roster_contrasts import ROOT, sha256
    from online_iteration_d11 import freeze

    x, y, g, ids = booking3.load_manifest()
    t, q, prev, stages, inner = next(cabin_exposure.sources("test", x, y, g, ids))
    order, b = late_stable.scored()
    np.testing.assert_array_equal(t, np.arange(len(y)))
    np.testing.assert_array_equal(order, ids[q])
    assert "Transported" not in x and not np.intersect1d(g[t], g[q]).size
    before = prev["main"]
    locked = (b >= 0.5) != (before >= 0.5)
    np.testing.assert_allclose(
        b, extra_transfer.decisions(np.zeros(len(q), int), stages, inner, before)[0], rtol=0, atol=1e-12
    )
    groups, fields = design(x, g)
    d, eta = pair_delta(fields, t, q, y[t])
    delta = np.where(locked, 0, d)
    pred = np.where(delta == 0, b, expit(odds(b) + delta))
    changed = (pred >= 0.5) != (b >= 0.5)
    np.testing.assert_array_equal(pred[locked], b[locked])
    assert np.all(np.logical_or.reduce(list(groups.values()))[q][changed])
    assert locked.sum() == 24 and changed.sum() == 17 and (changed & (pred >= 0.5)).sum() == 11
    src = REPORT / "bill_response.json"
    record = json.loads(src.read_text())
    vote = record["votes"]["panels"]
    proxies = [r for key, table in vote.items() if key != "test" for r in table.values()]
    assert len(proxies) == 11 and all(a["net"] > 0 and a["log_gain"] > 0 for a in proxies)
    info = vote["test"]["main"]
    assert info["changes"] == changed.sum() and info["direct"]["changes"] == np.sum(
        changed & ((eta >= 0) == (pred >= 0.5))
    )
    assert info["food"]["changes"] == np.sum(changed & ((stages[-1] >= 0.5) == (pred >= 0.5)))
    packet = dict(
        ids=order,
        parent=b,
        old=b,
        new=pred,
        weight=1.0,
        recipe="increment",
        locked=locked,
        with_ratios=eta,
        without_ratios=eta - 2 * d,
        previous=before,
    )
    evidence = dict(
        reference="59849904",
        protocols=[record["protocol"], record["transfer"]["protocol"], record["votes"]["protocol"]],
        method="Apply half the log-odds effect of refitting the two-response bill model with cross-booking ratio counts. Keep the 24 decisions previously adopted. No group selection.",
        limits="Repeated orders and prior selection. Historical votes are proxies. Only eight of the seventeen decisions agree with food_density. The increment does not improve that local model.",
        test=info,
        exploratory=True,
        sources={str(src.relative_to(ROOT)): sha256(src)},
    )
    return freeze("bill_response", packet, evidence, batch="d14")


if __name__ == "__main__":
    import argparse

    cli = argparse.ArgumentParser()
    cli.add_argument("--export", action="store_true")
    with threadpool_limits(1):
        if cli.parse_args().export:
            export()
        else:
            run()
