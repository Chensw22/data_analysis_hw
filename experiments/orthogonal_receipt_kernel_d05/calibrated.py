"""Test additive view evidence after isolating the calibration curve of the held-booking teacher."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.linalg import lstsq
from scipy.special import expit, logit
from sklearn.preprocessing import SplineTransformer
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.orthogonal_receipt_kernel_d05.run import (
    ART,
    comparison,
    features,
    fit,
    freeze,
    load_booking_conformity,
    replay,
    teacher_offset,
    views,
)

OUT = ART / "calibrated_view_kernels_d05"
REPORT = ROOT / "reports" / OUT.name
SEEDS = (8341, 15511)


def forecast(tag, ids, y, t, q, inputs):
    reg, bill, group = inputs
    assert not np.isin(group[t], group[q]).any()
    rows = np.r_[t, q]
    n = len(t)
    offset = teacher_offset(tag, t, q, ids)
    path = OUT / f"{tag}.npz"
    if not path.exists():
        spline = SplineTransformer(
            n_knots=5, degree=3, knots="quantile", include_bias=False, extrapolation="linear"
        )
        spline.fit(offset[:n, None])
        base = np.c_[np.ones(len(rows)), spline.transform(offset[:, None])]
        prob = expit(offset)
        weight = prob[:n] * (1 - prob[:n])
        root = np.sqrt(weight)[:, None]
        base_prob = fit(base, offset, y[t])
        # Permute complete receipt/registration pairs within each risk and payment-count stratum.
        cell = (np.minimum((prob * 10).astype(int), 9) * 6 + bill[rows, 10:15].sum(1)).astype(int)
        perm = np.arange(len(rows))
        rng = np.random.default_rng(441)
        for part in (np.arange(n), np.arange(n, len(rows))):
            for key in np.unique(cell[part]):
                selected = part[cell[part] == key]
                perm[selected] = rng.permutation(selected)
        np.testing.assert_array_equal(cell[perm], cell)
        result = []
        for seed in SEEDS:
            rng = np.random.default_rng(seed)
            order = rng.permutation(n)
            _, first = np.unique(group[t[order]], return_index=True)
            land = rng.choice(order[first], 192, replace=False)
            pair = np.column_stack([features(v, rows, n, land) for v in (reg, bill)])
            preds = []
            for raw in (pair, pair[perm]):
                projection = lstsq(base[:n] * root, raw[:n] * root, cond=1e-10, lapack_driver="gelsy")[0]
                residual = raw - base @ projection
                np.testing.assert_allclose(base[:n].T @ (weight[:, None] * residual[:n]), 0, atol=1e-7)
                preds.append(fit(np.c_[base, residual], offset, y[t]))
            result.append(preds)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            q=q,
            ids=ids[q],
            train=ids[t],
            labels=y[t],
            offset=offset,
            base=base_prob,
            p=result,
            seeds=SEEDS,
        )
        tmp.replace(path)
    with np.load(path) as z:
        for key, v in (
            ("ids", ids[q]),
            ("train", ids[t]),
            ("labels", y[t]),
            ("offset", offset),
            ("seeds", SEEDS),
        ):
            np.testing.assert_array_equal(z[key], v)
        return z["base"], z["p"]


def main():
    ids, y, best, known, later = load_booking_conformity()
    n = len(y)
    payload = views(ids)
    report = dict(
        reference=59376537,
        folds={},
        seeds=SEEDS,
        method="Calibrate the honest CatBoost logits with a cubic spline before adding features. Remove the teacher-information-weighted projection onto that spline from every registration and receipt Nystrom coordinate using only outer training passengers. Use two fresh feature landmark samples. Compare the mean real correction to the same fits with joint registration/receipt rows randomly displaced within teacher-risk decile and number of positive services. Transfer one quarter of the corrected versus calibration-only native log odds.",
        gate="Require positive overall transfer versus the incumbent and displaced features and improved native accuracy versus the spline readout, with a nonnegative later fold or three improving folds. Both landmark samples must match or beat the incumbent.",
    )
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as d:
        np.testing.assert_array_equal(ids, d["ids"])
        fold, res = d["folds"][0, :n], d["reserved"][:n]
    oof = np.full((6, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        tag = "full" if full else f"fold{k}"
        t = np.arange(n) if full else np.flatnonzero(~res & (fold != k))
        q = np.arange(n, len(ids)) if full else np.flatnonzero(known & (fold == k))
        base, ps = forecast(tag, ids, y, t, q, payload)
        real, sham = expit(logit(ps.clip(1e-7, 1 - 1e-7)).mean(0))

        def move(p):
            return replay(best[q], base, p, 0.25, 1e-7)

        pred = move(real)
        if full:
            report["changed_test"] = int(((pred >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                base,
                real,
                pred,
                report,
                version="rank_first_calibrated_view_kernels",
                weight=0.25,
            )
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [pred, move(sham), base, real, move(ps[0, 0]), move(ps[1, 0])]
        report["folds"][k] = comparison(y[q], best[q], pred)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[known], oof[2, known], oof[3, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            report["separate"] = [comparison(y[known], best[:n][known], v[known]) for v in oof[4:]]
            gains = [report[j]["net"] for j in ("all", "control", "native")]
            ok = (
                min(gains) > 0
                and min(v["net"] for v in report["separate"]) >= 0
                and (report["later"]["net"] >= 0 or sum(v["net"] > 0 for v in report["folds"].values()) >= 3)
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, [v["net"] for v in report["separate"]], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
