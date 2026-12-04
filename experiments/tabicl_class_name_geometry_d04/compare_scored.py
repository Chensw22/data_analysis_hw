"""Compare an equal log-odds average of the two geometry changes with the new public best."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_label_sensitive, representation_contexts

STUDY = "tabicl_class_name_geometry_d04"
CONTROL = "tabicl_label_sensitive_distance_d04"
REPORT = ROOT / "reports" / STUDY


def region_scores(study, tag, arm, ids, y, q):
    path = ART / study
    is_control = study == CONTROL
    geometries = path / (f"{tag}_geometry.npz" if is_control else f"{tag}_plan.npz")
    with np.load(geometries) as z:
        np.testing.assert_array_equal(q, z["q"])
        supports, route, train = z["supports"][arm], z["assignments"][arm], z["train"]
    p = np.full(len(q), np.nan)
    for c, s in enumerate(supports):
        mask = route == c
        assert len(np.unique(s)) == 2048 and np.isin(s, train).all()
        packet = path / (f"{tag}_true{c}.npz" if is_control else f"{tag}_{arm}_{c}.npz")
        with np.load(packet) as z:
            for key, expected in (("ids", ids[q[mask]]), ("training", ids[s]), ("labels", y[s])):
                np.testing.assert_array_equal(z[key], expected)
            p[mask] = z["p"]
    assert np.isfinite(p).all()
    return p


def main():
    original_result = json.loads((REPORT / "results.json").read_text())
    assert original_result["status"] in ("retired", "eligible")
    ids, y, best, known, late = load_label_sensitive()
    ids2, truth, previous, known2, late2 = load_crossed_region()
    for a, b in ((ids, ids2), (y, truth), (known, known2), (late, late2)):
        np.testing.assert_array_equal(a, b)
    n = len(y)
    oof = np.full((2, n), np.nan)
    report = dict(reference=59334900, previous_reference=59326492, source_trial=original_result["status"],
                  design="Average the two complete-model log odds equally, sharing the displaced regional expert once. This amounts to adding one eighth of the invariant versus label-sensitive native log-odds contrast to 59334900. The pending invariant trial uses the public best that was available at its launch.",
                  gate="Export the equal average only if the source invariant trial passes its original gate, the average beats 59334900 on the five held folds, is at least as accurate as the standalone invariant transfer, and preserves the late-fold accuracy of 59334900.",
                  folds={})
    contexts = list(representation_contexts(ids, n, known))
    for k in range(5):
        if str(k) not in original_result["folds"]:
            continue
        tag = f"fold{k}"
        q, _, native_parent = contexts[k]
        old = region_scores(CONTROL, tag, 0, ids, y, q)
        new = region_scores(STUDY, tag, 0, ids, y, q)
        standalone = replay(previous[q], native_parent, new, .25, 1e-7)
        combined = replay(best[q], old, new, .125, 1e-7)
        np.testing.assert_allclose(combined, expit((logit(best[q])+logit(standalone))/2),
                                   rtol=1e-6, atol=2e-7)
        oof[:, q] = [standalone, combined]
        report["folds"][k] = comparison(y[q], best[q], combined)
    obs = np.isfinite(oof[0])
    report["combined_vs_best"] = comparison(y[obs], best[:n][obs], oof[1, obs])
    report["combined_vs_standalone"] = comparison(y[obs], oof[0, obs], oof[1, obs])
    report["standalone_vs_best"] = comparison(y[obs], best[:n][obs], oof[0, obs])
    report["late"] = comparison(y[late], best[:n][late], oof[1, late])
    report["standalone_late_vs_best"] = comparison(y[late], best[:n][late], oof[0, late])
    eligible = (original_result["status"] == "eligible" and report["combined_vs_best"]["net"] > 0
                and report["combined_vs_standalone"]["net"] >= 0 and report["late"]["net"] >= 0)
    report["eligible"] = eligible
    if original_result["status"] == "eligible":
        np.testing.assert_array_equal(known, obs)
        q, _, previous_region = contexts[-1]
        old = region_scores(CONTROL, "full", 0, ids, y, q)
        new = region_scores(STUDY, "full", 0, ids, y, q)
        standalone = replay(previous[q], previous_region, new, .25, 1e-7)
        folder = ART / "proposal_rank_first_class_name_invariant_geometry"
        with np.load(folder / "prediction_packet.npz") as packet:
            for key, expected in (("ids", ids[q]), ("parent", previous[q]), ("old", previous_region),
                                  ("new", new), ("weight", .25), ("clip", 1e-7)):
                np.testing.assert_array_equal(packet[key], expected)
        import pandas as pd
        submitted = pd.read_csv(folder / "submission.csv")
        np.testing.assert_array_equal(submitted.PassengerId, ids[q])
        np.testing.assert_array_equal(submitted.Transported, standalone >= .5)
        report["standalone_sha256"] = sha256(folder / "submission.csv")
        report["standalone_test_changes_vs_best"] = int(((standalone >= .5) != (best[q] >= .5)).sum())
    if eligible:
        combo = replay(best[q], old, new, .125, 1e-7)
        np.testing.assert_allclose(combo, expit((logit(best[q])+logit(standalone))/2), rtol=1e-6, atol=2e-7)
        report["changed_test_vs_59334900"] = int(((best[q] >= .5) != (combo >= .5)).sum())
        freeze(ids[q], best[q], old, new, combo, report,
               version="rank_first_mean_of_class_geometries", weight=.125)
    (REPORT / "comparison_to_59334900.json").write_text(json.dumps(report, indent=2)+"\n")
    print(eligible, report["combined_vs_best"]["net"], report["standalone_vs_best"]["net"])


if __name__ == "__main__":
    main()
