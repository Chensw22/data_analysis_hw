"""Does restoring training cabins improve predictions for other, unchanged passengers?"""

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
from experiments.catboost_single_missing_d03.run import fit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03.run import estimator
from kaggle_workflow import sha256
from scored_context_incumbent import load_label_sensitive


def forecast(tag, ids, y):
    x, truth, roster, train, q, anchor, _, _, _ = inputs(tag)
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(truth, y)
    signature = sha256(OUT / "joint_planet.csv")
    tables, recovered = imputed_tables(x, ids, "joint_planet.csv")
    for t in tables:
        t["CabinOriginallyMissing"] = x.Deck.isna().astype(float)
    query = tables[0].iloc[q]
    parts = []
    for name, table in zip(("peer", "reconstructed", "displaced"), tables):
        path = OUT / f"{tag}_supports_{name}.npz"
        if not path.exists():
            model = estimator(4, False)
            model.fit(table.iloc[anchor], y[anchor])
            native = model.predict_proba(query)[:, 1]
            del model
            booster = fit(cat_frame(table), y, train)
            boosted = booster.predict_proba(cat_frame(query))[:, 1]
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temp,
                ids=ids[q],
                q=q,
                train=ids[train],
                anchor=ids[anchor],
                signature=signature,
                native=native,
                boosted=boosted,
            )
            temp.replace(path)
        with np.load(path) as z:
            for key, value in (
                ("q", q),
                ("ids", ids[q]),
                ("train", ids[train]),
                ("anchor", ids[anchor]),
                ("signature", signature),
            ):
                np.testing.assert_array_equal(z[key], value)
            parts.append(np.column_stack([z["native"], z["boosted"]]))
    parts = np.stack(parts)
    assert parts.shape == (3, len(q), 2) and np.isfinite(parts).all()
    return q, expit(logit(parts.clip(1e-7, 1 - 1e-7)).mean(axis=2)), recovered[q]


def main():
    torch.set_num_threads(1)
    ids, y, best, known, later = load_label_sensitive()
    n = len(y)
    oof = np.full((4, n), np.nan)
    restored = np.zeros(n, bool)
    report = dict(
        reference=59334900,
        folds={},
        source=sha256(OUT / "joint_planet.csv"),
        method="Change only training features in otherwise identical supervised fits: peer-only, globally reconstructed cabins, or matched displacement of the reconstructions. The queries always retain the peer-only values and an original-cabin-missing flag. Average the log odds of ordinary CatBoost and the four-view TabICL context before transferring half the difference.",
        gate="Require net gains versus incumbent and displaced transfer, a positive native gain, and either a nonnegative late fold or three positive folds. Stop after the two pilot folds if the physical transfer is nonpositive versus both the incumbent and displacement and the native accuracy has not improved.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, (old, real, displaced), has = forecast(tag, ids, y)
        new = replay(best[q], old, real, 0.5, 1e-7)
        placebo = replay(best[q], old, displaced, 0.5, 1e-7)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_on_test"] = int(((new >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(ids[q], best[q], old, real, new, report, version="rank_first_restored_cabin_supports")
            return
        oof[:, q] = [new, placebo, old, real]
        restored[q] = has
        report["folds"][k] = comparison(y[q], best[q], new)
        m = np.isfinite(oof[0])
        for name, mask in (
            ("all", m),
            ("query_without_reconstructed_fields", m & ~restored),
            ("later", later),
        ):
            report[name] = comparison(y[mask], best[:n][mask], oof[0, mask])
        report["control"] = comparison(y[m], oof[1, m], oof[0, m])
        report["native"] = comparison(y[m], oof[2, m], oof[3, m])
        gains = [report[s]["net"] for s in ("all", "control", "native")]
        positive_folds = sum(f["net"] > 0 for f in report["folds"].values())
        stop = k == 0 and max(gains) <= 0
        if k == 3:
            np.testing.assert_array_equal(m, known)
            stop = min(gains) <= 0 or (report["later"]["net"] < 0 and positive_folds < 3)
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "support_forecasts.json").write_text(json.dumps(report, indent=2) + "\n")
        print(tag, gains, report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
