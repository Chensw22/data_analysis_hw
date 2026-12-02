"""Estimate when a new Causilo vote should override the earlier scored ensemble."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold

from kaggle_workflow import sha256, validate_submission
from scored_causilo_incumbent import ART, ROOT, load

RELEASE = "proposal_rank_first_archive_support"


def archived_support(ids, y, old):
    # Each column records repeated disagreement with 59199611 across that model's partitions.
    sources = {
        "average_manifest_context_trees": "bayesian", "exact_receipt_permutations": "exact_decomposition",
        "joint_passenger_outcome_classes": "real_conditional", "local_outcome_collisions": "balanced_collisions",
        "match_foundation_context": "matched_context", "nested_booking_cabin_outcomes": "nested_likelihood",
        "protected_manifest_reconstruction": "protected_real", "transfer_berth_fields": "actual_shared_field",
    }
    support = []
    for source, key in sources.items():
        with np.load(ART/f"dec02_{source}/actions.npz") as saved:
            for name, expected in (("ids",ids), ("parent",old), ("y",y)):
                np.testing.assert_array_equal(saved[name], expected)
            assert saved[key].dtype == bool and saved[key].shape == old.shape
            support.append(saved[key])
    return np.column_stack(support)


def fit_offset(x, offset, target, train):
    # Use the scored 2:1 fusion as the prior mean of this logistic model.
    # Independent Gaussian priors limit the log-odds shift of sparse subgroups.
    penalty = np.full(x.shape[1], 12.)
    def objective(w):
        score = offset[train] + x[train] @ w
        loss = np.logaddexp(0, score).sum() - target[train] @ score
        return loss + .5 * (penalty * w) @ w, x[train].T @ (expit(score) - target[train]) + penalty*w
    model = minimize(objective, np.zeros(x.shape[1]), jac=True, method="BFGS")
    if not model.success and np.linalg.norm(model.jac, np.inf) > 1.e-5:
        raise RuntimeError(model.message)
    return model.x


def replay(packet):
    p_right = expit(packet["offset"] + packet["design"] @ packet["coefficients"])
    p_transport = np.where(packet["direction"], p_right, 1-p_right)
    return np.where(packet["disagree"], p_transport, packet["anchor"])


def freeze(ids, anchor, design, offset, direction, disagree, coefficients, decision, metrics):
    version = RELEASE.removeprefix("proposal_")
    local = ART / RELEASE
    report = ROOT / "reports" / RELEASE
    local.mkdir(exist_ok=True)
    report.mkdir(exist_ok=True)
    values = dict(ids=ids, anchor=anchor, design=design, offset=offset, direction=direction,
                  disagree=disagree, coefficients=coefficients)
    packet = local / "inputs.npz"
    if not packet.exists():
        np.savez_compressed(packet, **values)
    p = replay(values)
    with np.load(packet) as saved:
        np.testing.assert_array_equal(saved["ids"], ids)
        reloaded = replay(saved)
    np.testing.assert_array_equal(reloaded, p)
    np.testing.assert_array_equal(p >= .5, decision)
    previous = ART / "proposal_rank_first_causilo_incumbent/submission.csv"
    incumbent = pd.read_csv(previous)
    np.testing.assert_array_equal(incumbent.PassengerId, ids)
    np.testing.assert_array_equal(incumbent.Transported, anchor >= .5)
    csv = local / "submission.csv"
    pd.DataFrame(dict(PassengerId=ids, Transported=decision)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids, probability=p, reload_probability=reloaded)).to_csv(
        local / "test_probabilities.csv", index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"), version=version,
                    model_sha256=sha256(packet), reload_difference=0,
                    parents={"proposal_rank_first_causilo_incumbent":sha256(previous)},
                    changed=int((incumbent.Transported != decision).sum()))
    selection = dict(version=version, reference=59254610, validation=metrics,
                     rule="In disputes between the original ensemble and Causilo, fit regularized odds using the mean repeated support of eight earlier model families. Fitted on 469 early disputes for later orders and test. Chosen after comparing four local rules; late cohort was previously used.")
    for folder in (local, report):
        (folder/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
        (folder/"selection.json").write_text(json.dumps(selection, indent=2)+"\n")


def main():
    ids, y, anchor, known, later = load()
    n = len(y)
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["parent"]
    with np.load(ART / "causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        raw = z["causilo_full"].copy()
    actual = pd.read_csv(ART / "causilo_fullfit_d02/full_fit_probabilities.csv")
    np.testing.assert_array_equal(actual.PassengerId, ids[n:])
    raw[n:] = actual.probability
    frame = pd.concat([pd.read_csv(ROOT / "data/official" / f"{s}.csv", usecols=lambda c: c not in ("Name","Transported"))
                       for s in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    group = frame.PassengerId.str[:4]
    direction = raw >= .5
    disagree = direction != old
    evidence = np.abs(logit(raw.clip(.001,.999)))
    offset = evidence - np.log(2.)
    original = np.where(disagree & (offset > 0), direction, old)
    np.testing.assert_array_equal(original, anchor >= .5)
    target = direction[:n] == y
    early = np.flatnonzero((known & ~later) & disagree[:n])
    held = np.flatnonzero(later & disagree[:n])
    test = n + np.flatnonzero(disagree[n:])
    split = GroupKFold(n_splits=4, shuffle=True, random_state=36271)
    validations = [(early[a], early[b]) for a,b in split.split(early, groups=group.iloc[early])]
    validations.append((early, np.r_[held, test]))
    bills = frame[["RoomService","Spa","VRDeck","ShoppingMall","FoodCourt"]].gt(0).to_numpy()
    layout = np.column_stack([np.ones(len(ids)), evidence.clip(max=4), direction,
                frame.CryoSleep.eq(True), bills[:,:3].any(1) & bills[:,3:].any(1),
                frame.isna().any(axis=1), group.duplicated(keep=False)])
    support = archived_support(ids, y, old)
    bank = np.column_stack([layout[:,:2], support.mean(axis=1)*2-1])
    outputs = {}
    for name, design in {"global_odds":layout[:,:2], "conditional_odds":layout,
                         "mean_archive_support":bank, "model_specific_support":np.column_stack([bank, support])}.items():
        decision = original.copy()
        for train, query in validations:
            assert not np.isin(group.iloc[train], group.iloc[query]).any()
            coefficients = fit_offset(design, offset, target, train)
            score = offset[query] + design[query] @ coefficients
            decision[query] = np.where(score > 0, direction[query], old[query])
        edits = decision != original
        wrong = original[:n] != y
        outputs[name] = {tag: {"fixed":int((edits[:n] & mask & wrong).sum()),
                               "harmed":int((edits[:n] & mask & ~wrong).sum())}
                         for tag,mask in {"early":known & ~later,"later":later,"known":known}.items()}
        outputs[name]["test_changes"] = int(edits[n:].sum())
        np.savez_compressed(ART / f"causilo_disagreement_{name}.npz", ids=ids, prediction=decision)
        if name == "mean_archive_support":
            freeze(ids[n:], anchor[n:], design[n:], offset[n:], direction[n:], disagree[n:],
                   coefficients, decision[n:], outputs[name])
    report = dict(reference=59254610, early_disputes=len(early), later_disputes=len(held), test_disputes=len(test),
                  results=outputs, protocol="Fit only on disagreements of the old 59199611 and Causilo default. Four early group folds; fit on all early disputes for later orders and the official full-fit test predictions. Regularized incremental logistic fit around scored odds 2:1. Earlier incumbent feature construction and route selection repeatedly used the labelled corpus.")
    (ROOT/"reports/rank_first/causilo_disagreement_calibration.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
