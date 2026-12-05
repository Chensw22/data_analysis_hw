"""Condition four-class evidence on the distinct difficulty implied by each possible passenger outcome."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lookahead_boost_d05.residual import teacher_offset
from experiments.receipt_exception_d05.evaluate import average
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "hypothetical_difficulty_d05"
REPORT = ROOT / "reports" / OUT.name


def codes(odds, cut):
    return (odds[:, None] * np.array([-1.0, 1.0])[None, :] < cut).astype(int)


def decode(file, ids, y, t, query, training_logit, odds):
    with np.load(file) as z:
        s = z["s"]
        np.testing.assert_array_equal(z["q"], query)
        np.testing.assert_array_equal(z["ids"], ids[query])
        np.testing.assert_array_equal(z["train"], ids[s])
        pos = np.searchsorted(t, s)
        np.testing.assert_array_equal(t[pos], s)
        flag = codes(training_logit[pos], z["thresholds"])
        observed = y[s].astype(int)
        np.testing.assert_array_equal(2 * observed + flag[np.arange(len(s)), observed], z["labels"][0])
        select = codes(odds, z["thresholds"])
        joint = z["joint"].reshape(2, len(query), 2, 2)
    i = np.arange(len(query))
    no = joint[:, i, 0, select[:, 0]]
    yes = joint[:, i, 1, select[:, 1]]
    mass = no + yes
    assert (mass > 0).all() and (mass <= 1 + 1e-6).all()
    margin = joint[:, :, 1].sum(2)
    conditional = yes / mass
    return margin, average(margin, conditional), 1 - mass


def forecast(tag, ids, y, t, q):
    v = teacher_offset(tag, t, q, ids)
    learn, ask = v[: len(t)], v[len(t) :]
    # The stored median and binary comparison use the original teacher probability without a round trip.
    with np.load(ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz") as z:
        np.testing.assert_array_equal(z["support"], ids[t])
        learn = logit(z["scores"].clip(1e-7, 1 - 1e-7))
    ordinary = decode(ART / "risk_subclasses_d05" / f"{tag}_balanced.npz", ids, y, t, q, learn, ask)
    with np.load(ART / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        np.testing.assert_array_equal(z["train"], t)
        route = z["assignments"][0]
    region = np.full((3, 2, len(q)), np.nan)
    for c in range(6):
        mask = route == c
        region[:, :, mask] = decode(
            ART / "regional_difficulty_d05" / f"{tag}_region{c}.npz", ids, y, t, q[mask], learn, ask[mask]
        )
    assert np.isfinite(region).all()
    old = np.stack([average(ordinary[0], region[0]), ordinary[0], region[0]])
    new = np.stack([average(ordinary[1], region[1]), ordinary[1], region[1]])
    mass = np.stack([ordinary[2], region[2]])
    np.savez_compressed(OUT / f"{tag}.npz", q=q, ids=ids[q], old=old, new=new, excluded=mass)
    return old, new, mass


def main():
    OUT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((3, 2, len(y)), np.nan)
    new = old.copy()
    scores = old.copy()
    excluded = np.full((2, 2, len(y)), np.nan)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in (4, 0, 1, 2, 3):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, mass = forecast(f"fold{k}", ids, y, t, q)
        old[:, :, q], new[:, :, q], excluded[:, :, q] = a, b, mass
        scores[:, :, q] = replay(best[q], a, b, 0.5, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (3, 2, 1)))
    results = {}
    for i, scope in enumerate(("pooled", "ordinary", "regional")):
        results[scope] = []
        for j in range(2):
            results[scope].append(
                dict(
                    native=comparison(y[known], old[i, j, known], new[i, j, known]),
                    transfer=comparison(y[known], best[: len(y)][known], scores[i, j, known]),
                    later=comparison(y[later], best[: len(y)][later], scores[i, j, later]),
                )
            )

    def qualify(scope):
        real, ctrl = results[scope]
        net, placebo = real["transfer"]["net"], ctrl["transfer"]["net"]
        return net > 0 and (
            net >= placebo and real["later"]["net"] >= -1
            if scope == "pooled"
            else net > placebo and real["later"]["net"] > 0
        )

    pick = next((k for k in ("pooled", "regional") if qualify(k)), None)
    report.update(results=results, mean_excluded_mass=excluded[:, :, known].mean(2).tolist(), selection=pick)
    if (
        pick
        and (ART / "regional_difficulty_d05/full_region5.npz").is_file()
        and (ART / "risk_subclasses_d05/full_balanced.npz").is_file()
    ):
        t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        old, new, _ = forecast("full", ids, y, t, q)
        i = 0 if pick == "pooled" else 2
        a, b = old[i, 0], new[i, 0]
        final = replay(best[q], a, b, 0.5, 1e-7)
        report["test_changes"] = int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        freeze(ids[q], best[q], a, b, final, report, version="rank_first_hypothetical_difficulty", weight=0.5)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: [j["transfer"]["net"] for j in v] for k, v in results.items()}, pick, flush=True)


if __name__ == "__main__":
    main()
