"""Fit the scored global, local, and random-context contributions jointly on held bookings."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.ancestral_nine_amplitude_d03.expert_stack import fit
from experiments.causilo_full_control_d03.run import comparison, load_test, load_validation
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member

VERSION = "rank_first_learned_context_components"


def design(parent, global_model, local, ordinary):
    top, full, retrieved, sampled = (logit(np.clip(p, .001, .999)) for p in
                                     (parent, global_model, local, ordinary))
    return np.column_stack([np.ones(len(top)), top, full - top, retrieved - sampled, sampled - full])


def main():
    ids, y, parent, known, late = load_four_member()
    n = len(y)
    ordinary, full, local, fold = load_validation(ids, y, known)
    tx = design(parent[:n], full, local, ordinary)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as bank:
        group = bank["group"][:n]
    scopes = {"all": known, "later": late, **{f"fold{k}": known & (fold == k) for k in range(5)}}
    result = {}
    for width, name in ((2, "calibration"), (5, "components")):
        p = np.full(n, np.nan)
        for k in range(5):
            train = known & ~late & (fold != k)
            query = known & (fold == k)
            assert not np.intersect1d(group[train], group[query]).size
            theta = fit(tx[train, :width], y[train])
            p[query] = expit(tx[query, :width] @ theta)
            if k == 4:
                np.testing.assert_array_equal(late, query)
        result[name] = {k: comparison(y[m], parent[:n][m], p[m]) for k,m in scopes.items()}
        result[name]["late_and_test_coefficients"] = theta.tolist()

    ordinary_test, full_test, local_test = load_test(ids, n)
    x = design(parent[n:], full_test, local_test, ordinary_test)
    p = expit(x @ theta)
    changes = int(np.sum((parent[n:] >= .5) != (p >= .5)))
    evidence = dict(reference=59260190, method="The four-members' full-data, equal-size random-context and local "
                    "forecasts enter one ridge-logistic stack with the scored parent as the prior. "
                    "Calibration-only control uses the very same early held-booking rows.", results=result,
                    features=["bias", "parent odds", "full minus parent log odds", "local minus random log odds",
                              "random minus full log odds"], test_changes=changes)
    (ROOT / "reports/causilo_full_control_d03/learned.json").write_text(json.dumps(evidence, indent=2)+"\n")
    print({k:(v["all"]["net"],v["later"]["net"]) for k,v in result.items()}, changes)
    if not (result["components"]["all"]["net"] > 0 and result["components"]["later"]["net"] >= 0 and changes):
        return
    name = "proposal_" + VERSION
    folder, signed = ART / name, ROOT / "reports" / name
    for dest in (folder,signed):
        dest.mkdir(exist_ok=True)
    packet = folder / "prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet, ids=ids[n:], parent=parent[n:], full=full_test, local=local_test,
                            ordinary=ordinary_test, weights=theta)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        restored = expit(design(z["parent"], z["full"], z["local"], z["ordinary"]) @ z["weights"])
    np.testing.assert_array_equal(restored, p)
    csv = folder / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=p >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=p, reload_probability=restored)).to_csv(
        folder / "test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"), version=VERSION, training_rows=n,
                    changed=changes, model_sha256=sha256(packet), reload_difference=0)
    for dest in (folder,signed):
        for filename, content in [("manifest",manifest), ("selection",dict(version=VERSION, **evidence))]:
            (dest / f"{filename}.json").write_text(json.dumps(content, indent=2)+"\n")


if __name__ == "__main__":
    main()
