"""Combine the original nine continuous expert predictions with the scored forecast."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.ancestral_nine_amplitude_d03.run import join_votes, official
from experiments.causilo_full_control_d03.run import comparison
from export_selected_dissent_n24 import nine_votes
from full_roster_adaptive_bill_prior_n23 import EVIDENCE
from full_roster_booking_validation_n23 import FAMILIES, data
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member

VERSION = "rank_first_continuous_expert_stack"
REPORT = ROOT / "reports/ancestral_nine_amplitude_d03"
NAMES = [*FAMILIES, "mitra96", *EVIDENCE]


def features(parent, votes, kind):
    odds = logit(np.clip(parent, .001, .999))
    x = np.column_stack([np.ones(len(parent)), odds])
    if kind == "calibration":
        return x
    expert = logit(np.clip(votes, .001, .999))
    consensus = np.mean(expert, axis=1, keepdims=True)
    if kind == "consensus":
        return np.column_stack([x, consensus])
    return np.column_stack([x, consensus, expert - consensus])


def fit(x, target):
    # With no additional signal the prior returns the original forecast.
    prior = np.zeros(x.shape[1])
    prior[1] = 1.
    def objective(theta):
        score = x @ theta
        delta = theta - prior
        value = np.logaddexp(0., score).sum() - target @ score + 8 * (delta @ delta)
        return value, x.T @ (expit(score) - target) + 16 * delta
    result = minimize(objective, prior, jac=True, method="L-BFGS-B", options={"ftol": 1e-13})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def evaluate():
    ids, target, parent, known, late = load_four_member()
    raw, y, groups, historic_fold = data()
    n = len(y)
    np.testing.assert_array_equal(target, y)
    np.testing.assert_array_equal(ids[:n], raw.PassengerId)
    votes = join_votes(ids[:n], y, historic_fold)
    assert votes.shape == (n, len(NAMES)) and np.isfinite(votes).all()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        folds = design["folds"][0, :n]
    results, fitted, estimates = {}, {}, {}
    scopes = {"all":known, "later":late, **{f"fold{k}": known & (folds == k) for k in range(5)}}
    for kind in ("calibration", "consensus", "individual"):
        x = features(parent[:n], votes, kind)
        pred = np.full(n, np.nan)
        for k in range(5):
            train = known & ~late & (folds != k)
            query = known & (folds == k)
            assert not np.intersect1d(groups[train], groups[query]).size
            theta = fit(x[train], y[train])
            pred[query] = expit(x[query] @ theta)
            if k == 4:
                np.testing.assert_array_equal(query, late)
                fitted[kind] = theta.tolist()
        estimates[kind] = pred
        results[kind] = {tag:comparison(y[m], parent[:n][m], pred[m]) for tag,m in scopes.items()}
    for control in ("consensus", "calibration"):
        results["individual_vs_" + control] = {
            tag: comparison(y[m], estimates[control][m], estimates["individual"][m]) for tag,m in scopes.items()}
    report = dict(reference=59260190, experts=NAMES, results=results, full_coefficients=fitted,
                  method="Ridge logistic stacking. Controls are calibration alone and common mean expert log odds. "
                         "Weights for the later and competition forecasts use early bookings only. Each legacy "
                         "input withholds that passenger's booking but its training may contain other later bookings.")
    (REPORT / "expert_stack.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k:[v["all"]["net"],v["later"]["net"]] for k,v in results.items()}, flush=True)
    if results["individual"]["all"]["net"] > 0 and results["individual"]["later"]["net"] >= 0:
        test = pd.read_csv(ROOT / "data/raw/test.csv", usecols=lambda c:c != "Name")
        np.testing.assert_array_equal(ids[n:], test.PassengerId)
        mitra = official("proposal_online_first_counts15", ids[n:])
        test_votes = nine_votes(raw, test, y, groups, mitra)
        freeze(ids[n:], parent[n:], test_votes, np.asarray(fitted["individual"]), report)


def freeze(ids, parent, votes, theta, report):
    name = "proposal_" + VERSION
    folder = ART / name
    folder.mkdir(exist_ok=True)
    pred = expit(features(parent, votes, "individual") @ theta)
    packet = folder / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids, parent=parent, votes=votes, theta=theta)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        restored = expit(features(z["parent"], z["votes"], "individual") @ z["theta"])
    np.testing.assert_array_equal(restored, pred)
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=pred >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=pred, reload_probability=restored)).to_csv(
        folder / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT / "data/official/test.csv"), version=VERSION,
                    changed=int(np.sum((parent >= .5) != (pred >= .5))), model_sha256=sha256(packet),
                    training_rows=8693, reload_difference=0)
    signed = ROOT / "reports" / name
    signed.mkdir(exist_ok=True)
    for dest in (folder, signed):
        for filename, content in [("manifest", manifest), ("selection", dict(version=VERSION, **report))]:
            (dest / f"{filename}.json").write_text(json.dumps(content, indent=2) + "\n")
    print(name, manifest["changed"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        evaluate()
