"""Separate pure registration-by-receipt interactions from marginal kernel effects on held bookings."""

from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
from scipy.linalg import eigh, lstsq
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from exaone_validation_data import CATEGORICAL
from experiments.bart_receipt_slope_d04.run import data
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.global_bill_assignment_d05.coverage import remaining
from experiments.global_bill_assignment_d05.run import FEES
from experiments.lookahead_boost_d05.residual import teacher_offset
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "orthogonal_receipt_kernel_d05"
REPORT = ROOT / "reports" / OUT.name


def views(ids):
    frame, group, size, *_ = data(ids)
    reg = np.c_[
        pd.get_dummies(frame[CATEGORICAL], dtype=float),
        frame.Age,
        frame.CabinNumber,
        size,
        frame.Age.isna(),
        frame.CabinNumber.isna(),
    ]
    fees = frame[FEES].to_numpy(float)
    total = np.nansum(fees, axis=1)
    bill = np.c_[
        np.log1p(fees),
        np.isnan(fees),
        fees > 0,
        np.log1p(total),
        np.nan_to_num(fees) / np.maximum(1, total[:, None]),
    ]
    return reg, bill, group


def features(view, rows, n, landmarks):
    v = view[rows].copy()
    mid = np.nanmedian(v[:n], axis=0)
    v = np.where(np.isfinite(v), v, mid)
    v = ((v - v[:n].mean(0)) / v[:n].std(0).clip(0.2)).clip(-6, 6)
    d = cdist(v, v[landmarks], "sqeuclidean")
    scale = np.median(d[landmarks][d[landmarks] > 0])
    kernel = np.exp(-d / (2 * scale))
    ev, vec = eigh(kernel[landmarks])
    keep = np.flatnonzero(ev > 1e-7)[-24:]
    x = (kernel @ vec[:, keep]) / np.sqrt(ev[keep])
    x -= x[:n].mean(0)
    return x / np.sqrt(np.mean(np.sum(x[:n] ** 2, axis=1)))


def pure(a, b, base, n, weight):
    ab = (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)
    root = np.sqrt(weight)[:, None]
    coeff = lstsq(base[:n] * root, ab[:n] * root, cond=1e-10, lapack_driver="gelsy")[0]
    ab -= base @ coeff
    np.testing.assert_allclose(base[:n].T @ (weight[:, None] * ab[:n]), 0, atol=1e-6)
    return ab / np.sqrt(np.average(np.sum(ab[:n] ** 2, axis=1), weights=weight))


def fit(x, offset, y):
    n = len(y)

    def objective(b):
        eta = offset[:n] + x[:n] @ b
        return (np.logaddexp(0, eta) - y * eta).sum() + 2 * (b @ b), x[:n].T @ (expit(eta) - y) + 4 * b

    model = minimize(
        objective, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 250, "ftol": 1e-10}
    )
    assert model.success, model.message
    return expit(offset[n:] + x[n:] @ model.x)


def forecast(tag, ids, y, t, q, inputs):
    reg, bill, group = inputs
    assert not np.isin(group[t], group[q]).any()
    offset = teacher_offset(tag, t, q, ids)
    path = OUT / f"{tag}.npz"
    if not path.exists():
        n = len(t)
        rows = np.r_[t, q]
        rng = np.random.default_rng(441)
        seq = rng.permutation(n)
        _, first = np.unique(group[t[seq]], return_index=True)
        landmarks = rng.choice(seq[first], 192, replace=False)
        a, b = [features(v, rows, n, landmarks) for v in (reg, bill)]
        base = np.c_[np.ones(len(rows)), a, b]
        prob = expit(offset)
        w = prob[:n] * (1 - prob[:n])
        pred = [prob[n:], fit(base, offset, y[t])]
        # Preserve the joint risk and payment-count distribution separately in each outer role.
        cell = np.minimum((prob * 10).astype(int), 9) * 6 + bill[rows, 10:15].sum(1).astype(int)
        idx = np.arange(len(rows))
        for part in (np.arange(n), np.arange(n, len(rows))):
            for key in np.unique(cell[part]):
                selected = part[cell[part] == key]
                idx[selected] = rng.permutation(selected)
        np.testing.assert_array_equal(cell[idx], cell)
        for view in (b, b[idx]):
            interaction = pure(a, view, base, n, w)
            pred.append(fit(np.c_[base, interaction], offset, y[t]))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, ids=ids[q], train=ids[t], labels=y[t], offset=offset, landmarks=ids[t[landmarks]], pred=pred
        )
        tmp.replace(path)
    with np.load(path) as z:
        for k, v in (("ids", ids[q]), ("train", ids[t]), ("labels", y[t]), ("offset", offset)):
            np.testing.assert_array_equal(z[k], v)
        return z["pred"]


def main():
    ids, y, parent, known, later = load_booking_conformity()
    prev, held, old, unresolved = remaining()
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    assert prev["remaining"] == 361
    payload = views(ids)
    n = len(y)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as d:
        np.testing.assert_array_equal(ids, d["ids"])
        fold, res = d["folds"][0, :n], d["reserved"][:n]
    report = dict(
        reference=59376537,
        folds={},
        method="Use 192 distinct booking landmarks and up to 24 Gaussian Nystrom coordinates in each view (registration and receipt). Fit a regularized logistic correction to honest booking-held CatBoost offsets. Compare an additive correction against a full tensor product after removing its weighted least-squares projection on every additive feature. Weights are the teacher's Bernoulli information. The matched control reassigns receipt coordinates only within teacher-risk decile and positive-service count, separately for training and queries. All arms retain the original two marginal views.",
        gate="Require positive transferred accuracy versus the scored parent and scrambled interaction and positive native accuracy versus additive kernels, plus a nonnegative late fold or three improving folds.",
    )
    oof = np.full((6, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        t = np.arange(n) if full else np.flatnonzero(~res & (fold != k))
        q = np.arange(n, len(ids)) if full else np.flatnonzero(known & (fold == k))
        tag = "full" if full else f"fold{k}"
        teacher, add, real, null = forecast(tag, ids, y, t, q, payload)
        pred = replay(parent[q], add, real, 0.25, 1e-7)
        if full:
            report["changed_test"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
            freeze(
                ids[q],
                parent[q],
                add,
                real,
                pred,
                report,
                version="rank_first_orthogonal_receipt_kernel",
                weight=0.25,
            )
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [pred, replay(parent[q], add, null, 0.25, 1e-7), teacher, add, real, null]
        report["folds"][k] = comparison(y[q], parent[q], pred)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], parent[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[known], oof[3, known], oof[4, known])
            report["teacher"] = comparison(y[known], oof[2, known], oof[4, known])
            report["later"] = comparison(y[later], parent[:n][later], oof[0, later])
            miss = old != y[known]
            for name, vs in (("family", oof[2:, known]), ("native_only", oof[4:5, known])):
                dissent = np.any((vs >= 0.5) != old, axis=0)
                if name == "native_only":
                    dissent &= np.all((oof[[2, 3, 5]][:, known] >= 0.5) == old, axis=0)
                report[name] = dict(
                    fixed=int((unresolved & dissent & miss).sum()),
                    harmed=int((unresolved & dissent & ~miss).sum()),
                )
            gains = [report[j]["net"] for j in ("all", "control", "native")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["family"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
