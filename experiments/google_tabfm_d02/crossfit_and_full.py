"""Complete the booking-disjoint TabFM predictions and a separate full training fit."""
import json
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch

from evaluate import DESIGN, ROOT, SHA256, WEIGHTS, TabFMClassifier, load_manifest, load_model


def logits(probability):
    return logit(probability.astype(np.float64).clip(1e-8, 1 - 1e-8))


def predictions(train, ask, source_name, x, y, group, ids, model):
    assert not np.isin(group[train], group[ask]).any()
    path = WEIGHTS / f"four_member_{source_name}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(ids[ask], z["query_ids"])
            np.testing.assert_array_equal(ids[train], z["train_ids"])
            assert z["sha256"].item() == SHA256
            return z["probability"]
    start = time.monotonic()
    estimator = TabFMClassifier(model=model, n_estimators=4, random_state=441, batch_size=1)
    estimator.fit(x.iloc[train], y[train])
    probability = estimator.predict_proba(x.iloc[ask])[:, 1]
    assert np.isfinite(probability).all() and np.ptp(probability) > .1
    np.savez_compressed(path, query_ids=ids[ask], train_ids=ids[train], probability=probability,
                        sha256=SHA256, seconds=time.monotonic()-start)
    print(source_name, len(train), len(ask), round(time.monotonic()-start, 1), flush=True)
    return probability


def combine(champion, candidate):
    return {"champion": champion, "tabfm":candidate, "equal_logit":(champion + candidate) / 2,
            "quarter_tabfm": .75 * champion + .25 * candidate}


def compare(outcomes, reference, labels):
    result = {}
    for kind, value in outcomes.items():
        right = (value >= 0) == labels
        before = (reference >= 0) == labels
        result[kind] = {"rows": len(labels), "correct": int(right.sum()),
                        "fixed": int((right & ~before).sum()), "harmed":int((~right & before).sum()),
                        "log_loss": float(np.logaddexp(0, np.where(labels,-value,value)).mean())}
    return result


def run():
    torch.set_num_threads(2)
    model = load_model().to("mps")
    x, y, group, ids = load_manifest()
    n = len(y)
    for col in x.select_dtypes(include=["string", "category", "object"]):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["group"], group)
        np.testing.assert_array_equal(z["y"], y)
        fold, reserved = z["folds"][0, :n], z["reserved"][:n]
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["y"],y)
        known, late, old = z["known"], z["later"], z["parent"]
    with np.load(ROOT / "artifacts/causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        local_parent = logits(z["causilo_full"][:n]) + np.where(old[:n], np.log(2), -np.log(2))
    assert (late & ~known).sum() == 0
    assert known.sum() == 8532 and late.sum() == 1033
    probabilities = np.full(n, np.nan)
    with np.load(WEIGHTS / "mps_members4_context7659_query1033.npz") as z:
        np.testing.assert_array_equal(ids[:n][late], z["ids"])
        np.testing.assert_array_equal(ids[:n][~reserved], z["context_ids"])
        probabilities[late] = z["prediction"]
    region = {}
    for k in range(4):
        train = np.flatnonzero(~reserved & (fold != k))
        ask = np.flatnonzero((fold == k) & ~reserved)
        assert not np.isin(group[train],group[:n][reserved]).any()
        probability = predictions(train, ask, f"early_fold{k}", x, y, group, ids, model)
        probabilities[ask] = probability
        mask = known & (fold == k)
        region[f"fold{k}"] = compare(combine(local_parent[mask],logits(probabilities[mask])), local_parent[mask], y[mask])
        print("compare", k, region[f"fold{k}"]["equal_logit"],flush=True)
    assert np.isfinite(probabilities[known]).all()
    for key,mask in (("all",known),("early",known & ~late),("later",late)):
        region[key] = compare(combine(local_parent[mask],logits(probabilities[mask])),local_parent[mask],y[mask])
    test = np.arange(n, len(ids))
    pred = predictions(np.arange(n), test, "full", x, y, group, ids, model)
    root = ROOT / "artifacts/proposal_rank_first_causilo_incumbent"
    actual = pd.read_csv(root / "test_probabilities.csv", float_precision="round_trip")
    np.testing.assert_array_equal(ids[test], actual.PassengerId)
    submitted = pd.read_csv(root / "submission.csv")
    np.testing.assert_array_equal(ids[test],submitted.PassengerId)
    parent = logits(actual.probability.to_numpy())
    np.testing.assert_array_equal(parent >= 0,submitted.Transported.to_numpy())
    test_result = {key: int(((a >= 0) != (parent >= 0)).sum()) for key,a in combine(parent,logits(pred)).items()}
    out = ROOT / "reports/google_tabfm_1_1_d02/crossfit_and_full.json"
    out.write_text(json.dumps(dict(reference=59254610,sha256=SHA256, mode="native BF16 MPS, 4 members",
        local=region,actual_test_rows=len(pred),test_changed=test_result,design="Earlier four booking folds exclude the reserved later group; "
        "the fifth fold is the previously measured later holdout. Full pipeline uses all 8693 labels and returns all 4277 actual test probabilities. "
        "Equal logit was fixed prior to the full folds; quarter weight is a secondary blend."),indent=2)+"\n")
    np.savez_compressed(WEIGHTS / "four_member_all_probabilities.npz",known=known, ids=ids, y=y,
                        comparable_probability=probabilities[known], test_probability=pred)
    print("all",region["all"],"test changes",test_result,flush=True)


if __name__ == "__main__":
    run()
