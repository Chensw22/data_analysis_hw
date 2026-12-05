"""Learn where to trust a reversible target encoding using inner disjoint-booking predictions."""

from pathlib import Path
import json
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_exception_d05.worker import OUT, rules
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports" / OUT.name
MODES = ("shared", "conditional", "permuted")


def features(p):
    scores = logit(np.clip(p, 1e-7, 1 - 1e-7))
    return scores[:, 0], scores[:, 1:] - scores[:, :1]


def design(d, strata, mode):
    if mode == "shared":
        return d
    return np.column_stack((d, *[d * (strata == v)[:, None] for v in range(4)]))


def fit_coeffs(p, y, strata, inner, mode):
    base, difference = features(p)
    if mode == "permuted":
        rng = np.random.default_rng(441)
        for k in np.unique(inner):
            for v in np.unique(strata):
                rows = np.flatnonzero((inner == k) & (strata == v))
                difference[rows] = difference[rng.permutation(rows)]
    a = design(difference, strata, mode)
    penalty = np.full(a.shape[1], 32.0)
    penalty[:2] = 8.0

    def loss(b):
        score = base + a @ b
        return (np.logaddexp(0, score) - y * score).sum() + 0.5 * penalty @ b**2, a.T @ (
            expit(score) - y
        ) + penalty * b

    model = minimize(
        loss, np.zeros(a.shape[1]), jac=True, method="L-BFGS-B", bounds=[(-1.0, 1.0)] * a.shape[1]
    )
    assert model.success, model.message
    return model.x


def fold(tag, x, ids, groups, y, gates, strata, t, q):
    path = OUT / f"{tag}_inner_trees.npz"
    splits = list(GroupKFold(n_splits=3, shuffle=True, random_state=441).split(t, groups=groups[t]))
    inner = np.empty(len(t), int)
    for k, (learn, held) in enumerate(splits):
        assert not np.intersect1d(groups[t[learn]], groups[t[held]]).size
        inner[held] = k
    if not path.exists():
        p = np.full((len(t), 3), np.nan)
        for learn, held in splits:
            train, ask = t[learn], t[held]
            p[held, 0] = fit(x, y, train).predict_proba(x.iloc[ask])[:, 1]
            for j, g in enumerate(gates.values(), 1):
                enc = np.logical_xor(y, g[: len(y)]).astype(int)
                s = fit(x, enc, train).predict_proba(x.iloc[ask])[:, 1]
                p[held, j] = np.where(g[ask], 1 - s, s)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, ids=ids[t], inner=inner, p=p, labels=y[t])
        tmp.replace(path)
    with np.load(path) as z:
        for key, val in (("ids", ids[t]), ("inner", inner), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        p = z["p"]
    assert np.isfinite(p).all()
    with np.load(OUT / f"{tag}_tree.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["train"], ids[t])
        outer = np.column_stack([z[k] for k in ("direct", "receipt", "sleep")])
    offset, d = features(outer)
    coeff = {k: fit_coeffs(p, y[t], strata[t], inner, k) for k in MODES}
    heads = {k: expit(offset + design(d, strata[q], k) @ coeff[k]) for k in MODES}
    np.savez_compressed(OUT / f"{tag}_conditional.npz", ids=ids[q], q=q, direct=outer[:, 0], **heads)
    return outer[:, 0], heads, {k: b.tolist() for k, b in coeff.items()}


def main():
    import subprocess

    x, y, groups, ids = load_manifest()
    aligned, labels, best, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids, aligned)
    np.testing.assert_array_equal(y, labels)
    gates = rules(x)
    strata = 2 * gates["receipt"].astype(int) + gates["sleep"].astype(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    scores = {key: np.full(len(y), np.nan) for key in MODES}
    report = dict(
        reference=59376537, protocol=sha256(REPORT / "conditional_protocol.json"), coefficients={}, folds={}
    )
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(groups[t], groups[q]).size
        old, heads, coeff = fold(f"fold{k}", x, ids, groups, y, gates, strata, t, q)
        report["coefficients"][str(k)] = coeff
        for key, p in heads.items():
            scores[key][q] = replay(best[q], old, p, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores["conditional"][q])
        print(k, report["folds"][str(k)]["net"], flush=True)
    for score in scores.values():
        np.testing.assert_array_equal(np.isfinite(score), known)
    all_metrics = {key: comparison(y[known], best[: len(y)][known], p[known]) for key, p in scores.items()}
    net = all_metrics["conditional"]["net"]
    report.update(
        all=all_metrics,
        full_fit=net > 0
        and net >= max(row["net"] for row in all_metrics.values())
        and report["folds"]["4"]["net"] >= 0,
    )
    if report["full_fit"]:
        if not (OUT / "full_tree.npz").exists():
            subprocess.run(
                [sys.executable, str(Path(__file__).with_name("worker.py")), "tree", "full"], check=True
            )
        t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        assert not np.intersect1d(groups[t], groups[q]).size
        old, heads, coeff = fold("full", x, ids, groups, y, gates, strata, t, q)
        report["coefficients"]["full"] = coeff
        p = heads["conditional"]
        final = replay(best[q], old, p, 0.25, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(
            ids[q],
            best[q],
            old,
            p,
            final,
            report,
            version="rank_first_conditional_exception_encoding",
            weight=0.25,
        )
    (REPORT / "conditional.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v["net"] for k, v in all_metrics.items()}, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
