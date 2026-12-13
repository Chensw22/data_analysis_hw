"""Evaluate and freeze a small set of local proposals. No online actions."""

import json
from shutil import copyfile
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14.evaluate import (
    ART,
    ROOT,
    OUT,
    REPORT,
    SEEDS,
    MODELS,
    RECIPES,
    setup,
    reference,
    inputs,
    add_pooled,
    summary,
    odds,
    sha256,
)
from experiments.local_d14.sensitivity import stress
from online_iteration_d11 import freeze

# First choice, two increasingly broad extensions, and a tree-seed fallback.
PICKS = ("bills", "complement", "stack", "pooled")
METHODS = {
    "censor": "Train a predictor under every single-charge omission. Apply 0.6 of the difference for paying passengers missing one charge.",
    "retail": "Swap FoodCourt and ShoppingMall on Earth training examples and paying Earth queries. Apply 0.6 of the smaller correction if prediction-time and training augmentation agree.",
    "party": "Half correction from relative risks of passengers on the same booking without positive spend by the target passenger.",
    "share": "Model bill shares and age contrasts within bookings for passengers with positive spend.",
    "local": "Recalibrate both neighborhood models with the broad component multiplied by 0.25 and a centered target-population indicator.",
}


def archive(ids):
    prior = {}
    for path in sorted((ROOT / "reports").glob("*/online_attempts/*.json")):
        record = json.loads(path.read_text())
        if record["run"].startswith("proposal_d14_"):
            continue
        csv = ART / path.parents[1].name / "submission.csv"
        assert sha256(csv) == record["file_sha256"]
        frame = pd.read_csv(csv)
        np.testing.assert_array_equal(ids, frame.PassengerId)
        assert frame.Transported.dtype == bool
        prior[record["file_sha256"]] = frame.Transported.to_numpy()
    assert len(prior) >= 232
    return prior


def write_proposal(name, s, d, row, prior):
    ids, _, y, current, *_ = s
    n = len(y)
    parent = current[n:]
    components = RECIPES[name]
    paths = [ART / (MODELS[k.rstrip("5")] + ".npz") for k in components]
    if any(k.endswith("5") for k in components):
        paths.extend(OUT / f"bills_{seed}.npz" for seed in SEEDS)
    packet = dict(
        ids=ids[n:], parent=parent, old=np.full(4277, 0.5), new=expit(d), weight=1.0, recipe="increment"
    )
    expected = odds(parent) + d >= 0
    np.testing.assert_array_equal(parent * np.exp(d) >= 1 - parent, expected)
    assert not any(np.array_equal(expected, pred) for pred in prior.values())
    method = [
        METHODS[k.rstrip("5")] + (" Average five tree seeds." if k.endswith("5") else "") for k in components
    ]
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=method,
        sources={str(p.relative_to(ROOT)): sha256(p) for p in paths},
        validation={k: v for k, v in row.items() if k != "stress"},
        details="reports/local_d14/shortlist.json",
    )
    proposal = freeze(name, packet, evidence, batch="d14")
    folder = ART / proposal
    labels = pd.read_csv(folder / "submission.csv")
    p = pd.read_csv(folder / "test_probabilities.csv")
    assert labels.Transported.dtype == bool and p.probability.between(0, 1).all()
    np.testing.assert_array_equal(p.PassengerId, ids[n:])
    np.testing.assert_array_equal(labels.PassengerId, ids[n:])
    np.testing.assert_array_equal(p.probability, p.reload_probability)
    np.testing.assert_array_equal(p.probability >= 0.5, expected)
    np.testing.assert_array_equal(labels.Transported, expected)
    digest = sha256(folder / "submission.csv")
    assert digest not in prior
    for filename in ("manifest.json", "selection.json"):
        assert (ROOT / "reports" / proposal / filename).read_bytes() == (folder / filename).read_bytes()
    prior[digest] = expected
    return dict(name=name, file=str((folder / "submission.csv").relative_to(ROOT)), sha256=digest)


def run():
    s = setup()
    ids, groups, y, current, held, views, anchors, gates = s
    n = len(y)
    ref = reference(s)
    shifts = inputs(s)
    add_pooled(ids, shifts)
    results = summary(s, ref, shifts)
    tests = stress(s, ref, shifts)
    delta = {k: sum(shifts[p]["delta"] for p in parts) for k, parts in RECIPES.items()}
    changed = {k: (odds(current[n:]) + d >= 0) != (current[n:] >= 0.5) for k, d in delta.items()}
    for k, row in results.items():
        row["stress"] = tests[k]
        print(k, row["fold"]["net_by_fold"], row["alt"]["net_by_fold"], tests[k])
    prior = archive(ids[n:])
    report = dict(
        date="2026-12-13",
        prepared_for="2026-12-14",
        status="local only",
        submissions=0,
        reference="59789584",
        reference_public_score=0.83797,
        seeds=[1401, *SEEDS],
        primary=dict(
            rows=8532,
            unavailable=161,
            correct=int(((ref[:n] >= 0.5) == y)[anchors["fold"][2]].sum()),
            proxy_disagreements=int(
                ((ref[:n] >= 0.5) != (anchors["fold"][1][:n] >= 0.5))[anchors["fold"][2]].sum()
            ),
            source="Matched model recipe on five reused booking splits. Recomputed four missing sets of regional predictions. Fold 4 and test outputs verified against archived probabilities.",
        ),
        alternate=dict(
            rows=8693,
            correct=int(((anchors["alt"][1][:n] >= 0.5) == y).sum()),
            source="Different booking split and proxy ensemble. Same passengers, not an independent test.",
        ),
        matched="1033 passengers from fold 4, already included in primary.",
        caveat="Adaptive screening on historical data, including 42 bill, 39 party and 63 neighborhood variants. Small differences have no established statistical or leaderboard advantage.",
        diagnostics="Net = fixed minus harmed. Log gain is summed log likelihood in nats. Reassign changes inner calibration bookings only. Tree changes CatBoost seed only. Both in seed order excluding 1401. Cross matrices use those four assignments as rows and the four tree seeds as columns. Repeated measurements on the same outcomes.",
        historical_files_checked=len(prior),
        results=results,
        shortlist=[],
        pairwise_test_differences={},
    )
    folder = OUT / "shortlist"
    folder.mkdir(exist_ok=True)
    for j, k in enumerate(PICKS):
        assert results[k]["fold"]["net"] > 0 and results[k]["alt"]["net"] > 0
        entry = write_proposal(k, s, delta[k], results[k], prior)
        ready = folder / f"{j + 1:02d}_{k}.csv"
        copyfile(ROOT / entry["file"], ready)
        assert sha256(ready) == entry["sha256"]
        report["shortlist"].append(dict(**entry, ready=str(ready.relative_to(ROOT))))
        report["pairwise_test_differences"][k] = {
            other: int((changed[k] != changed[other]).sum()) for other in PICKS[:j]
        }
    report["test_union"] = int(np.logical_or.reduce([changed[k] for k in PICKS]).sum())
    REPORT.mkdir(exist_ok=True, parents=True)
    (REPORT / "shortlist.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["pairwise_test_differences"], report["test_union"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
