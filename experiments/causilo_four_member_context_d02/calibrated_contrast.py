"""Calibrate local and ordinary component odds on earlier held bookings before taking their difference."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_four_member_context_d02.full_contrast import measure, PARENT
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member

VERSION = "rank_first_calibrated_context_contrast"


def odds(p):
    return logit(np.clip(p, 1e-7, 1 - 1e-7))


def calibrate(scores, target):
    # Independent weak Gaussian priors on intercept and slope change, centered at identity.
    def objective(theta):
        bias, slope_change = theta
        score = bias + (1 + slope_change) * scores
        diff = expit(score) - target
        loss = np.logaddexp(0., score).sum() - target @ score + 2 * (theta @ theta)
        return loss, np.array([diff.sum(), scores @ diff]) + 4 * theta
    fit = minimize(objective, np.zeros(2), jac=True, method="L-BFGS-B",
                   bounds=[(None, None), (-1., None)], options={"ftol": 1e-14})
    assert fit.success
    return fit.x


def predict(parent, local, ordinary, a, b):
    return expit(odds(parent) + .5 * ((a[0] + a[1]*local) - (b[0] + b[1]*ordinary)))


def main():
    ids, y, parent, known, late = load_four_member()
    n = len(y)
    test_source = ART / PARENT / "prediction_packet.npz"
    with np.load(ART / "causilo_four_member_context_d02/aligned.npz") as cv, np.load(test_source) as full:
        np.testing.assert_array_equal(cv["ids"], ids[:n])
        np.testing.assert_array_equal(cv["updated"], parent[:n])
        np.testing.assert_array_equal(full["ids"], ids[n:])
        local = odds(np.r_[cv["cluster4"], full["cluster4"]])
        ordinary = odds(np.r_[cv["ordinary4"], full["ordinary4"]])
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        folds, groups = design["folds"][0,:n], design["group"]
    separate, shared = np.full(len(ids), np.nan), np.full(len(ids), np.nan)
    parameters = {}
    for k in range(5):
        train = np.flatnonzero(known & ~late & (folds != k))
        query = np.flatnonzero(known & (folds == k))
        if k == 4:
            np.testing.assert_array_equal(query, np.flatnonzero(late))
            query = np.r_[query, np.arange(n, len(ids))]
        assert not np.intersect1d(groups[train], groups[query]).size
        a, b = calibrate(local[train], y[train]), calibrate(ordinary[train], y[train])
        common = calibrate(np.r_[local[train], ordinary[train]], np.tile(y[train], 2))
        separate[query] = predict(parent[query], local[query], ordinary[query], a, b)
        shared[query] = predict(parent[query], local[query], ordinary[query], common, common)
        parameters[k] = dict(local=a.tolist(), ordinary=b.tolist(), shared=common.tolist(), fit_rows=len(train))
    scopes = {"all":known, "later":late, **{f"fold{k}":known & (folds==k) for k in range(5)}}
    result = {tag:{scope:measure(y[m], parent[:n][m], revised[:n][m]) for scope,m in scopes.items()}
              for tag,revised in (("separate",separate), ("shared_control",shared))}
    gains = [result["separate"][f"fold{k}"]["net"] for k in range(5)]
    changes = int(((parent[n:] >= .5) != (separate[n:] >= .5)).sum())
    eligible = changes > 0 and sum(gains)>0 and gains[4]>=0 and sum(v>0 for v in gains)>=3
    selection = dict(version=VERSION, reference=59260190, fit=parameters, validations=result, test_changes=changes,
                     source_sha256=sha256(test_source), eligible=bool(eligible),
                     design="Independent Platt calibration for the retrieved and the ordinary model, with shared "
                            "calibration as a control. Fit using earlier out-of-booking component probabilities only. "
                            "No historical votes or incumbent forecasts enter the calibration. Earlier source fits "
                            "overlap across folds; the later and test cohorts are absent from calibration.")
    report = ROOT / "reports/causilo_calibrated_context_d03"
    report.mkdir(exist_ok=True)
    (report / "results.json").write_text(json.dumps(selection, indent=2) + "\n")
    print(gains, changes, result["separate"]["all"], result["shared_control"]["all"], flush=True)
    if not eligible:
        return
    name = "proposal_" + VERSION
    folder, report = ART / name, ROOT / "reports" / name
    for dest in (folder, report):
        dest.mkdir(exist_ok=True)
    packet = folder / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids[n:], parent=parent[n:], local=local[n:], ordinary=ordinary[n:],
                            local_params=parameters[4]["local"], ordinary_params=parameters[4]["ordinary"])
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        restored = predict(z["parent"],z["local"],z["ordinary"],z["local_params"],z["ordinary_params"])
    np.testing.assert_array_equal(restored, separate[n:])
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=restored >= .5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=separate[n:], reload_probability=restored)).to_csv(
        folder / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv, ROOT/"data/official/test.csv"), version=VERSION, training_rows=n,
                    changed=changes, model_sha256=sha256(packet), reload_difference=0)
    for dest in (folder, report):
        for filename, data in (("manifest.json", manifest), ("selection.json", selection)):
            (dest / filename).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
