"""Test whether new foundation models can overturn the scored incumbent on held bookings."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent
ART = ROOT / "artifacts"
PARENT = "proposal_d01_replicated_missing_receipts"


def route(x, y, train, query):
    model = LogisticRegression(C=.2, max_iter=400)
    model.fit(x[train], y[train])
    return model.predict_proba(x[query])[:, 1] >= .5


def main():
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as packet:
        ids, y, parent, early, later = (packet[k] for k in ("ids", "y", "parent", "early", "later"))
    data = []
    for name in ("causilo", "lightpfn"):
        with np.load(ART / f"{name}_d02/aligned.npz") as packet:
            np.testing.assert_array_equal(packet["ids"], ids)
            data.append(packet[name])
            tree = packet["reference"]
    with np.load(ART / "dec02_retrain_nori_fare_contexts/reserved-raw-80971_aligned.npz") as packet:
        np.testing.assert_array_equal(ids, packet["ids"])
        np.testing.assert_array_equal(parent, packet["parent"])
        # Nori emits regression estimates of the binary outcome, including values just outside [0, 1].
        data.extend([packet["probabilities"][:, 1].clip(0, 1), tree])
    n = len(y)
    submission = pd.read_csv(ART / PARENT / "submission.csv")
    np.testing.assert_array_equal(submission.PassengerId, ids[n:])
    np.testing.assert_array_equal(submission.Transported, parent[n:])
    group = np.array([s[:4] for s in ids])
    p = np.column_stack(data)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    opposite = np.where(parent[:, None], 1-p, p)
    log_odds = logit(opposite.clip(.001,.999))
    x = np.column_stack((log_odds, log_odds.min(axis=1), log_odds.max(axis=1), parent))
    y_wrong = y != parent[:n]
    early_rows = np.flatnonzero(early)
    query = np.r_[np.flatnonzero(later), np.arange(n, len(ids))]
    assert not np.isin(group[early_rows], group[query]).any()
    # The evaluation orders are excluded from the fit of every new source and router.
    # Historic incumbent predictions on labelled passengers are a development replay.
    votes = {"unanimous": (opposite > .5).all(axis=1)}
    routed = np.zeros((len(ids), 3), bool)
    halves = GroupKFold(2, shuffle=True, random_state=77351)
    for train, held in halves.split(early_rows, groups=group[early_rows]):
        t, h = early_rows[train], early_rows[held]
        routed[h,0] = route(x, y_wrong, t, h)
    routed[query,0] = route(x, y_wrong, early_rows, query)
    for col, (train, _) in enumerate(halves.split(early_rows, groups=group[early_rows]), 1):
        routed[query,col] = route(x, y_wrong, early_rows[train], query)
    votes["routed"] = routed[:,0]
    votes["replicated"] = routed.all(axis=1)
    result = {}
    for name, edits in votes.items():
        regions = {"later":later} if name == "replicated" else {"early_diagnostic":early, "later":later}
        result[name] = {region: {"fixed":int((mask & edits[:n] & y_wrong).sum()),
                                 "harmed":int((mask & edits[:n] & ~y_wrong).sum())}
                        for region, mask in regions.items()}
        result[name]["test_edits"] = int(edits[n:].sum())
    report = {"parent_ref":59199611, "inputs":["Causilo light","LightPFN","fare Nori","tree mean"],
              "early":int(early.sum()), "later":int(later.sum()), "results":result,
              "interpretation":"The later orders were reused in historical research; the new source models and new router exclude these labels. Early diagnostic cross-fits of the router can share upstream training labels across folds."}
    (ROOT / "reports/rank_first/foundation_votes.json").write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(ART / "first_place_foundation_votes.npz", ids=ids, parent=parent, **votes)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
