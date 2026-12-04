"""Average outcome forecasts over admissible rooms before transferring receipt evidence."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cabin_slot_matching_d04.forecast import cat_frame, imputed_tables
from experiments.cabin_slot_matching_d04.matching import OUT, REPORT
from experiments.cabin_slot_matching_d04.receipt_posterior import ARMS
from experiments.catboost_single_missing_d03.run import fit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256
from scored_context_incumbent import load_label_sensitive


def forecast(tag, ids, y, rooms, signature):
    x, truth, roster, train, q, anchor, _, _, _ = inputs(tag)
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(truth, y)
    mask = np.array([len(rooms.get(pid, [])) > 1 for pid in ids[q]])
    ask = q[mask]
    options = [rooms[pid] for pid in ids[ask]]
    path = OUT / f"{tag}_marginals.npz"
    if not path.exists():
        tables, _ = imputed_tables(x, ids, "joint_planet.csv")
        support = tables[1]
        support["CabinOriginallyMissing"] = x.Deck.isna().astype(float)
        sizes = [len(d) for d in options]
        candidates = support.iloc[np.repeat(ask, sizes)].copy()
        expanded = [r for d in options for r in d]
        candidates["Deck"] = [r["lane"][0] for r in expanded]
        candidates["Side"] = [r["lane"][1] for r in expanded]
        candidates["CabinNumber"] = [r["room"] if r["room"] >= 0 else np.nan for r in expanded]
        icl = estimator(4, False)
        icl.fit(support.iloc[anchor], y[anchor])
        cat = fit(cat_frame(support), y, train)
        conditional = np.column_stack(
            [icl.predict_proba(candidates)[:, 1], cat.predict_proba(cat_frame(candidates))[:, 1]]
        )
        pooled = []
        for d, p in zip(options, np.split(conditional, np.cumsum(sizes)[:-1])):
            w = np.array([[r[a] for a in ARMS] for r in d])
            assert np.allclose(w.sum(axis=0), 1)
            by_model = w.T @ p
            pooled.append(expit(logit(by_model.clip(1e-7, 1 - 1e-7)).mean(axis=1)))
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            q=q,
            ids=ids[ask],
            train=ids[train],
            anchor=ids[anchor],
            signature=signature,
            forecast=pooled,
            conditional=conditional,
        )
        temp.replace(path)
    with np.load(path) as z:
        for key, value in (
            ("q", q),
            ("ids", ids[ask]),
            ("train", ids[train]),
            ("anchor", ids[anchor]),
            ("signature", signature),
        ):
            np.testing.assert_array_equal(z[key], value)
        f = z["forecast"]
    assert f.shape == (len(ask), 3) and np.isfinite(f).all()
    p = np.full((len(q), 3), 0.5)
    p[mask] = f
    return q, p, mask


def main():
    torch.set_num_threads(1)
    posterior = json.loads((REPORT / "receipt_posterior.json").read_text())
    signature = sha256(OUT / "room_posterior.json")
    assert signature == posterior["posterior_sha256"]
    report = dict(
        reference=59334900,
        signature=signature,
        folds={},
        method="Among passengers with more than one feasible room, predict their transported probability in each alternative room using the same two fits. Marginalize each model over each of the three joint room distributions before pooling model log odds. Transfer half the receipt-versus-registration log odds change; the separate control compares registration to uniform physical completions.",
        gate="The receipt model must beat both comparison models on masked-room log loss before testing. The outcome transfer must have positive five-fold net versus the incumbent and the registration-only control, and nonnegative later-fold net.",
    )
    study = REPORT / "marginal_forecasts.json"
    results = posterior["pooled"]
    if results["receipts"]["log_loss"] >= min(results[a]["log_loss"] for a in ARMS[:2]):
        report["status"] = "retired_at_cabin_validation"
        study.write_text(json.dumps(report, indent=2) + "\n")
        return
    ids, y, best, known, later = load_label_sensitive()
    rooms = json.loads((OUT / "room_posterior.json").read_text())
    n = len(y)
    oof = np.full((2, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, f, mask = forecast(tag, ids, y, rooms, signature)
        uniform, reg, paid = f.T
        corrected = replay(best[q], reg, paid, 0.5, 1e-7)
        control = replay(best[q], uniform, reg, 0.5, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["test_changed"] = int(((corrected >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(ids[q], best[q], reg, paid, corrected, report, version="rank_first_receipt_room_marginal")
            return
        oof[:, q] = [corrected, control]
        report["folds"][k] = dict(ambiguous=int(mask.sum()), delta=comparison(y[q], best[q], corrected))
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            ok = min(report[s]["net"] for s in ("all", "control")) > 0 and report["later"]["net"] >= 0
            report["status"] = "eligible" if ok else "retired"
            study.write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], report["all"]["net"], report["control"]["net"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
