"""Estimate the remaining value of a legacy vote given its original tree confidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import ART, load_four_member

DIRECTORY = "ancestral_nine_amplitude_d03"
BASE_VOTE = np.log(2.)


def fit(base, sign, confidence, truth, adaptive):
    # The design removes the original vote, then fits its new low-confidence
    # weight and a nonnegative increment for a fully confident vote.
    design = np.column_stack([sign, sign * confidence]) if adaptive else sign[:, None]
    prior = np.zeros(design.shape[1])
    prior[0] = BASE_VOTE

    def objective(weights):
        score = base + design @ weights
        difference = weights - prior
        loss = np.logaddexp(0., score).sum() - truth @ score + 2 * (difference @ difference)
        gradient = design.T @ (expit(score) - truth) + 4 * difference
        return loss, gradient

    result = minimize(objective, prior, jac=True, method="L-BFGS-B",
                      bounds=[(0., None)] * design.shape[1], options={"ftol": 1e-13})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main():
    ids, y, parent, known, late = load_four_member()
    n = len(y)
    with np.load(ART / DIRECTORY / "sources.npz") as source:
        np.testing.assert_array_equal(source["ids"], ids)
        np.testing.assert_array_equal(source["known"], known)
        active = source["hard_nine"] & source["gate"]
        sign = np.where(source["old"], 1., -1.)
        confidence = np.abs(2 * source["nine"] - 1.)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        np.testing.assert_array_equal(design["y"], y)
        folds, groups = design["folds"][0, :n], design["group"]
    base = logit(np.clip(parent, 1e-15, 1 - 1e-15)) - sign * BASE_VOTE
    predictions = {key: parent.copy() for key in ("fixed", "constant", "adaptive")}
    parameters = {}
    for k in range(5):
        train = np.flatnonzero(active[:n] & known & ~late & (folds != k))
        query = np.flatnonzero(active[:n] & known & (folds == k))
        if k == 4:
            np.testing.assert_array_equal(known & (folds == k), late)
            query = np.r_[query, np.flatnonzero(active[n:]) + n]
        assert not np.intersect1d(groups[train], groups[query]).size
        parameters[k] = {"training_rows": len(train)}
        predictions["fixed"][query] = expit(base[query] + sign[query] * BASE_VOTE * confidence[query])
        for key in ("constant", "adaptive"):
            weights = fit(base[train], sign[train], confidence[train], y[train], key == "adaptive")
            strength = weights[0] + (weights[1] * confidence[query] if key == "adaptive" else 0.)
            predictions[key][query] = expit(base[query] + sign[query] * strength)
            parameters[k][key] = weights.tolist()
    release = ART / "proposal_rank_first_recovered_nine_amplitude"
    scored = pd.read_csv(release / "submission.csv")
    np.testing.assert_array_equal(scored.PassengerId, ids[n:])
    np.testing.assert_array_equal(scored.Transported, predictions["fixed"][n:] >= .5)
    scopes = {"all": known, "later": late, **{f"fold{k}": known & (folds == k) for k in range(5)}}
    result = {}
    for name, before, after in [("constant", parent, predictions["constant"]),
                                ("adaptive", parent, predictions["adaptive"]),
                                ("vs_constant", predictions["constant"], predictions["adaptive"]),
                                ("vs_fixed", predictions["fixed"], predictions["adaptive"])]:
        result[name] = {key: comparison(y[m], before[:n][m], after[:n][m]) for key, m in scopes.items()}
        result[name]["test_changes"] = int(np.sum((before[n:] >= .5) != (after[n:] >= .5)))
    eligible = (result["adaptive"]["later"]["net"] > 0 and result["adaptive"]["all"]["net"] > 0
                and result["vs_constant"]["all"]["net"] > 0 and result["vs_fixed"]["all"]["net"] > 0
                and result["vs_fixed"]["test_changes"] > 0)
    report = dict(reference="59260190", fixed_reference="59293243", parameters=parameters,
                  note="Use only an early passenger's own out-of-booking prediction to fit the new vote. "
                       "Some earlier legacy base fits include other later bookings. The later holdout is "
                       "absent from weight fitting. Ordinary constant weight is trained on identical rows.",
                  results=result, eligible=eligible)
    (ROOT / "reports" / DIRECTORY / "calibration.json").write_text(json.dumps(report, indent=2) + "\n")
    print(parameters[4], {k: (v["all"]["net"], v["later"]["net"], v["test_changes"]) for k,v in result.items()})
    if eligible:
        np.savez_compressed(ART / DIRECTORY / "calibrated.npz", ids=ids, probability=predictions["adaptive"],
                            base=base, sign=sign, active=active, confidence=confidence,
                            weights=parameters[4]["adaptive"])


if __name__ == "__main__":
    main()
