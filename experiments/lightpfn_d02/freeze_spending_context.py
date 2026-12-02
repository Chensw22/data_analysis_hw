"""Fit both spending contexts on the complete roster and freeze the half-strength log-odds update."""
import gc
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit
import torch

from run import DESIGN, ROOT, load_manifest, model_factory

sys.path.insert(0, str(ROOT))
from causilo_spending_context import log_odds
from kaggle_workflow import sha256, validate_submission
from scored_causilo_incumbent import RUN as PARENT, load as scored_parent

NAME = "proposal_rank_first_spending_context"
VERSION = NAME.removeprefix("proposal_")
FEES = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall"]


def replay(champion, pooled, specialist):
    return expit(log_odds(champion) + .5 * (log_odds(specialist) - log_odds(pooled)))


def audit_cv(ids, y, champion, known, late, paid):
    source = ROOT / "artifacts/causilo_spending_context_full.npz"
    with np.load(source) as stored:
        np.testing.assert_array_equal(ids, stored["ids"])
        np.testing.assert_array_equal(champion, stored["anchor"])
        validation = replay(stored["anchor"], stored["pooled"], stored["conditional"])
        np.testing.assert_array_equal(stored["revised"], validation)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        fold = z["folds"][0, :len(y)]
    regions = {"all": known, "early": known & ~late, "later": late, "positive": known & paid[:len(y)],
               "no_positive": known & ~paid[:len(y)]}
    regions.update({f"fold{k}":known & (fold == k) for k in range(5)})
    correct = (validation[:len(y)] >= .5) == y
    original = (champion[:len(y)] >= .5) == y
    measures = {key: dict(rows=int(mask.sum()), fixed=int((mask & correct & ~original).sum()),
                          harmed=int((mask & ~correct & original).sum()), correct=int((mask & correct).sum()),
                          previous_correct=int((mask & original).sum())) for key,mask in regions.items()}
    prior = json.loads((ROOT / "reports/rank_first/causilo_spending_context_full.json").read_text())
    for key, value in prior["results"]["incumbent_increment"].items():
        if key in measures:
            for field in ["rows","fixed","harmed"]:
                assert value[field] == measures[key][field]
    return measures


def train(fields, y, group, ids, paid):
    torch.set_num_threads(3)
    n = len(y)
    assert not np.isin(group[:n], group[n:]).any()
    trained = []
    result = np.full(len(ids)-n, np.nan)
    factory = model_factory("causilo_full")
    for active in (False, True):
        start = time.monotonic()
        bank = np.flatnonzero(paid[:n] == active)
        query = np.flatnonzero(paid[n:] == active)
        model = factory()
        assert model.mode == "default" and model.random_state == 441 and model.max_context is None
        model.fit(fields.iloc[bank], y[bank])
        result[query] = model.predict_proba(fields.iloc[n+query])[:, 1]
        # Same fitted classifier, dispersed test rows and different query batch: independent inference check.
        spot = query[np.linspace(0, len(query)-1, 13, dtype=int)]
        secondary = model.predict_proba(fields.iloc[n+spot])[:, 1]
        difference = float(np.max(np.abs(result[spot] - secondary)))
        np.testing.assert_allclose(result[spot], secondary, atol=2.e-5, rtol=0)
        trained.append(dict(observed_positive=active, train=len(bank), test=len(query),
                            seconds=time.monotonic()-start, repeated_query_rows=len(spot), max_repeated_query_difference=difference))
        print("fitted",trained[-1],flush=True)
        del model
        gc.collect()
    assert np.isfinite(result).all() and (result >= 0).all() and (result <= 1).all()
    return result, trained


def run():
    fields, y, group, ids = load_manifest()
    n = len(y)
    assert (n, len(ids)-n) == (8693, 4277)
    paid = fields[FEES].gt(0).any(axis=1).to_numpy()
    aligned, truth, champion, known, late = scored_parent()
    np.testing.assert_array_equal(ids, aligned)
    np.testing.assert_array_equal(y, truth)
    measures = audit_cv(ids, y, champion, known, late, paid)
    parent = ROOT/"artifacts"/PARENT
    source_manifest = json.loads((ROOT/"reports"/PARENT/"manifest.json").read_text())
    source_packet = parent/"prediction_packet.npz"
    assert sha256(source_packet) == source_manifest["model_sha256"]
    with np.load(source_packet) as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        pooled = z["raw"]
    metadata = ROOT/"reports/causilo_fullfit_d02/manifest.json"
    evidence = json.loads(metadata.read_text())
    actual = ROOT/"artifacts/causilo_fullfit_d02/full_fit_probabilities.csv"
    assert sha256(actual) == evidence["files_sha256"][str(actual.relative_to(ROOT))]
    pooled_csv = pd.read_csv(actual, float_precision="round_trip")
    np.testing.assert_array_equal(ids[n:], pooled_csv.PassengerId)
    np.testing.assert_array_equal(pooled, pooled_csv.probability)
    deployed = pd.read_csv(parent/"test_probabilities.csv", float_precision="round_trip")
    np.testing.assert_array_equal(ids[n:], deployed.PassengerId)
    np.testing.assert_array_equal(champion[n:], deployed.probability)
    target, report = ROOT/"artifacts"/NAME, ROOT/"reports"/NAME
    target.mkdir(exist_ok=True)
    packet = target/"prediction_packet.npz"
    if packet.exists():
        with np.load(packet) as old:
            np.testing.assert_array_equal(ids[n:], old["ids"])
            np.testing.assert_array_equal(champion[n:], old["champion"])
            np.testing.assert_array_equal(pooled, old["pooled"])
            np.testing.assert_array_equal(paid[n:], old["observed_positive"])
            specialist = old["specialist"]
            trained = json.loads(old["training"].item())
    else:
        specialist, trained = train(fields, y, group, ids, paid)
        np.savez_compressed(packet, ids=ids[n:], observed_positive=paid[n:], champion=champion[n:],
                            pooled=pooled, specialist=specialist, training=json.dumps(trained))
    test_score = replay(champion[n:], pooled, specialist)
    with np.load(packet) as saved:
        reloaded = replay(saved["champion"], saved["pooled"], saved["specialist"])
    np.testing.assert_array_equal(test_score, reloaded)
    changes = (test_score >= .5) != (champion[n:] >= .5)
    df = pd.DataFrame({"PassengerId":ids[n:], "Transported":test_score >= .5})
    df.to_csv(target/"submission.csv",index=False)
    check = validate_submission(target/"submission.csv", ROOT/"data/official/test.csv")
    hits = [item.parent.parent.name for item in (ROOT/"reports").glob("*/online_attempts/*.json")
            if item.parent.parent.name != NAME and json.loads(item.read_text()).get("file_sha256") == check["sha256"]]
    assert not hits, hits
    probs = target/"test_probabilities.csv"
    pd.DataFrame({"PassengerId":ids[n:], "probability":test_score, "reload_probability":reloaded}).to_csv(probs,index=False)
    roundtrip = pd.read_csv(probs, float_precision="round_trip")
    np.testing.assert_array_equal(ids[n:], roundtrip.PassengerId)
    np.testing.assert_array_equal(reloaded, roundtrip.reload_probability)
    np.testing.assert_array_equal(df.Transported, pd.read_csv(target/"submission.csv").Transported)
    manifest = dict(**check, version=VERSION, training_rows=n, changed=int(changes.sum()),
                    model_sha256=sha256(packet), reload_difference=0, parent_submission_sha256=source_manifest["sha256"])
    selection = dict(version=VERSION, reference=59254610, historical_public_accuracy=.83235,
                     validation=measures, full_training=trained, submitted=False,
                     source_files_sha256={"parent_model":sha256(source_packet), "pooled_full_probabilities":sha256(actual),
                                           "full_validation_packet":sha256(ROOT/"artifacts/causilo_spending_context_full.npz")},
                     transfer="Add exactly half the difference of specialist and pooled logits to the actual deployed champion logit. "
                              "All three probabilities are clipped to [0.001, 0.999]. Two four-member CPU classifiers use the "
                              "original seed 441 and 15 features with disjoint support by any observed positive service bill.",
                     official_test_changes={"all": int(changes.sum()), "positive":int((changes & paid[n:]).sum()),
                                            "no_positive":int((changes & ~paid[n:]).sum())})
    report.mkdir(exist_ok=True)
    for directory in (target, report):
        for filename, value in [("manifest.json",manifest),("selection.json",selection)]:
            (directory/filename).write_text(json.dumps(value,indent=2)+"\n")
    print(json.dumps(manifest), flush=True)
    print(json.dumps(measures),flush=True)


if __name__ == "__main__":
    run()
