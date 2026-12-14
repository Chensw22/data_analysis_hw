"""Test what a narrower amount match adds beyond wider counts and known purchase attributes."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    bill_ratios,
    booking3,
    booking3_eval,
    cabin_exposure,
    extra_transfer,
    late_stable,
    ratio_extension,
)
from experiments.local_d14.roster_contrasts import FEES, REPORT, odds

ARMS = ("main", "training_only", "raw")
equal = np.testing.assert_array_equal


def background(x, g):
    amounts = x[FEES].fillna(0).to_numpy(float)
    total = amounts.sum(1)
    categories = pd.get_dummies(x[["Deck", "Side", "Destination"]], dummy_na=True, dtype=float).to_numpy()
    return np.c_[
        np.ones(len(g)),
        categories,
        x.Age.fillna(27) / 30,
        x.Age.isna().astype(float),
        np.log(x.BookingSize),
        x.CabinNumber.fillna(-1) / 1000,
        np.log1p(amounts) / 5,
        amounts / np.maximum(1, total[:, None]),
        np.log1p(total) / 5,
        (amounts > 0).sum(1) / 3,
    ]


def fields(data, common, ref=None):
    def pair(width):
        return np.column_stack(
            (bill_ratios.design(data, radius=width, ref=ref)[1], ratio_extension.outer_peak(data, width, ref))
        )

    wide = pair(1.0)
    return pair(0.5) - wide, np.c_[wide, common]


def fit(features, eligible, t, y, p, q, project=True):
    assert t.shape == y.shape == p.shape and np.all((p > 0) & (p < 1))
    d, design = features
    rows = eligible[t]
    use = eligible[q]
    weight = (p * (1 - p))[rows]
    src, dst = t[rows], q[use]
    a, b = d[src], d[dst]
    if project:
        X = design[src]
        h = X.T * weight
        coef = np.linalg.solve(h @ X + np.eye(X.shape[1]), h @ a)
        a, b = a - X @ coef, b - design[dst] @ coef
    gamma = np.linalg.solve((a.T * weight) @ a + 16 * np.eye(a.shape[1]), a.T @ (y[rows] - p[rows]))
    result = np.zeros(len(q))
    result[use] = b @ gamma
    return result, gamma


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    data = bill_ratios.inputs(x, g)
    eligible = data[2] & data[4]
    base = background(x, g)
    whole = fields(data, base)
    result = dict(
        protocol="a9755c2c",
        reference="59849904",
        limits="Preliminary associations on new folds had been inspected. Other panels reuse the same labeled orders.",
    )

    def predict(t, q, labels, teacher):
        ref = np.zeros(len(ids), bool)
        ref[t] = True
        restricted = fields(data, base, ref)
        return [
            fit(a, eligible, t, labels, teacher, q, project)
            for a, project in ((whole, True), (restricted, True), (whole, False))
        ]

    result["panels"] = evaluate(x, y, g, ids, eligible, ARMS, predict)
    (REPORT / "narrow_amount.json").write_text(json.dumps(result, indent=2) + "\n")


def evaluate(
    x,
    y,
    g,
    ids,
    eligible,
    arms,
    predict,
    *,
    logit_weights=None,
    groups=None,
    teacher_required=True,
    earlier=False,
):
    panels = {}
    if teacher_required:
        design = np.c_[
            booking3_eval.inputs(x, g)[0],
            x.CabinNumber.to_numpy(),
            x.Side.eq("S").fillna(False).to_numpy(float),
        ]
    for key in (*extra_transfer.KEYS, "matched", "test"):
        rows = []
        folds = []
        parents = {}
        adjustments = []
        slopes = []
        for j, (t, q, prev, stages, inner) in enumerate(cabin_exposure.sources(key, x, y, g, ids)):
            assert not np.intersect1d(g[t], g[q]).size
            labels = y[t]
            teacher = None
            if teacher_required:
                teacher = booking3_eval.inner_teacher(design[t], g[t], labels, np.arange(len(t)))
            values = predict(t, q, labels, teacher)
            adjustments.append(np.stack([v[0] for v in values]))
            slopes.append([v[1].round(5).tolist() for v in values])
            rows.append(q)
            folds.append(np.full(len(q), j))
            parents.setdefault("local", []).append(np.stack((stages[-1], np.zeros(len(q), bool))))
            if earlier and key in extra_transfer.KEYS:
                parents.setdefault("trappist", []).append(np.stack((stages[1], np.zeros(len(q), bool))))
            if key in ("matched", "test"):
                for name, parent in prev.items():
                    b = extra_transfer.decisions(np.zeros(len(q), int), stages, inner, parent)[0]
                    lock = (b >= 0.5) != (parent >= 0.5)
                    if key == "test":
                        order, verified = late_stable.scored()
                        equal(order, ids[q])
                        np.testing.assert_allclose(b, verified, atol=1e-12, rtol=0)
                        assert lock.sum() == 24
                    parents.setdefault(name, []).append(np.stack((b, lock)))
        idx = np.concatenate(rows)
        fold = np.concatenate(folds)
        assert len(np.unique(idx)) == len(idx) == {"matched": 8532, "test": 4277}.get(key, len(y))
        delta = np.column_stack(adjustments)
        assert np.isfinite(delta).all() and not delta[:, ~eligible[idx]].any()
        rec = panels[key] = dict(eligible=int(eligible[idx].sum()), coefficients=slopes)
        for k, values in parents.items():
            b, lock = np.column_stack(values)
            table = rec[k] = {}
            for arm, d in zip(arms, delta, strict=True):
                if logit_weights is not None:
                    d = logit_weights[arm] * np.where(eligible[idx], d - odds(b), 0.0)
                p = np.where(lock.astype(bool) | (d == 0), b, expit(odds(b) + d))
                diff = (b >= 0.5) != (p >= 0.5)
                if key == "test":
                    table[arm] = dict(changes=int(diff.sum()), up=int(np.sum(diff & (p >= 0.5))))
                else:
                    r = booking3_eval.summary(y[idx], g[idx], fold, b, p)
                    table[arm] = {
                        m: r[m] for m in ("fixed", "harmed", "net", "correct", "log_gain", "by_fold")
                    }
                    table[arm]["order_interval"] = r["orders"]["interval"]
                if groups and arm == "main":
                    detail = table[arm]["groups"] = {}
                    for name, mask in groups.items():
                        rows_used = mask[idx]
                        change = diff & rows_used
                        part = detail[name] = dict(rows=int(rows_used.sum()), changes=int(change.sum()))
                        if key != "test":
                            score = booking3_eval.compare(
                                y[idx], b, odds(p) - odds(b), np.flatnonzero(rows_used)
                            )
                            part.update(net=score["net"], log_gain=score["log_gain"])
                    assert sum(v["changes"] for v in detail.values()) == int(diff.sum())
                    if key != "test":
                        assert sum(v["net"] for v in detail.values()) == r["net"]
            if key == "test":
                print(key, k, table, flush=True)
            else:
                print(
                    key,
                    k,
                    [(r["net"], r["log_gain"]) for r in table.values()],
                    table["main"]["by_fold"],
                    flush=True,
                )
    return panels


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
