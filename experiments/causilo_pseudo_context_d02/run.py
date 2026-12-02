"""Compare equal-sized Light contexts using labeled and pseudo-labeled singleton bookings."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/lightpfn_d02"))
from run import DESIGN, load_manifest, model_factory


def context_bookings(eligible, groups, goal, rng):
    group, counts = np.unique(groups[eligible], return_counts=True)
    members = []
    available = goal
    for index in rng.permutation(len(group)):
        if counts[index] <= available:
            members.append(group[index])
            available -= counts[index]
        if available == 0:
            break
    assert available == 0
    return eligible[np.isin(groups[eligible], members)]


def balanced_singletons(pool, target, rng):
    selections = [rng.choice(pool[target[pool] == c], 256, replace=False) for c in (0, 1)]
    return np.concatenate(selections)


def score(probability, labels, previous):
    actual = probability >= .5
    changed = actual != previous
    right = actual == labels
    loss = -np.log(np.where(labels, probability, 1 - probability).clip(1e-8)).mean()
    return dict(correct=int(right.sum()), fixed=int((changed & right).sum()), harmed=int((changed & ~right).sum()),
                log_loss=float(loss))


def run(seed=12021):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    x, y, group, ids = load_manifest()
    n = len(y)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(group, z["group"])
        fold, held = z["folds"][0], z["reserved"]
    all_q = np.flatnonzero(fold == 4)
    train = np.flatnonzero(~held[:n])
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(y, z["y"])
        ask = np.flatnonzero(z["later"])
        old = z["parent"]
    assert np.isin(ask, all_q).all() and not np.isin(group[train], group[all_q]).any()
    tree = ROOT / "artifacts/causilo_full_d02"
    teacher = np.full(len(ids), np.nan)
    for k in range(5):
        q = np.flatnonzero(fold == k)
        source = np.flatnonzero(~held[:n] & (fold[:n] != k))
        assert not np.isin(group[source], group[np.r_[ask, q]]).any()
        with np.load(tree / f"fold{k}.npz") as z:
            np.testing.assert_array_equal(source, z["train"])
            np.testing.assert_array_equal(ids[q], z["ids"])
            teacher[q] = z["p"]
    assert np.isfinite(teacher).all()
    ref = expit(logit(teacher[ask].clip(1e-8, 1 - 1e-8)) + np.where(old[ask], np.log(2), -np.log(2)))
    with np.load(ROOT / "artifacts/causilo_d02/fold4.npz") as z:
        np.testing.assert_array_equal(z["train"], train)
        np.testing.assert_array_equal(z["ids"], ids[all_q])
        native = z["p"][np.searchsorted(all_q, ask)]
    labels = teacher >= .5
    confident = np.maximum(teacher, 1-teacher) >= .95
    _, back, count = np.unique(group, return_inverse=True, return_counts=True)
    solo = count[back] == 1
    test_pool = np.flatnonzero((np.arange(len(ids)) >= n) & solo & confident)
    assert np.isin(test_pool, all_q).all()
    rng = np.random.default_rng(seed)
    pseudo = balanced_singletons(test_pool, labels, rng)
    # Leave eligible labeled singletons out of the common context so matched confidence strata have enough rows.
    common = context_bookings(train, group, 1536, rng)
    remaining = np.setdiff1d(train[solo[train]], common)
    actual = balanced_singletons(remaining, y, rng)
    strong = balanced_singletons(remaining[confident[remaining]], y, rng)
    ordering = rng.permutation(2048)
    model = model_factory("causilo")()
    outputs = dict(teacher=teacher[ask], public_blend=ref, archived_light=native)
    for name, additional in [("common_only", None), ("true_random", actual), ("true_confident", strong), ("pseudo", pseudo)]:
        if additional is None:
            source = common
            training_label = y[source]
        else:
            source = np.r_[common, additional][ordering]
            extra = labels[additional] if name == "pseudo" else y[additional]
            training_label = np.r_[y[common], extra][ordering]
        assert not np.isin(group[ask], group[source]).any()
        assert not np.isin(group[ask], group[pseudo]).any()
        assert not np.isin(group[train], group[pseudo]).any()
        assert len(np.unique(source)) == len(source)
        model.fit(x.iloc[source], training_label.astype(int))
        outputs[name] = model.predict_proba(x.iloc[ask])[:, 1]
        print(name, score(outputs[name], y[ask], ref >= .5), flush=True)
    comparisons = {k: {base: score(probability, y[ask], outputs[base] >= .5)
                         for base in ("archived_light", "public_blend", "true_random", "true_confident", "common_only")}
                   for k, probability in outputs.items()}
    report = dict(reference=59254610, seed=seed, target_rows=len(ask), common_context=len(common), added_rows=len(pseudo),
                  added_positive=int(labels[pseudo].sum()), eligible_unlabeled=int(len(test_pool)),
                  selected_certainty_min=float(np.maximum(teacher[pseudo],1-teacher[pseudo]).min()),
                  added_pseudo_hash=hashlib.sha256(ids[pseudo].tobytes()).hexdigest(), comparisons=comparisons,
                  design="Held later bookings, with original default four-member teacher trained only on earlier bookings. "
                         "Pseudo rows come exclusively from the unlabeled official test roster, independent of all training and evaluation bookings. "
                         "Compare 1,536 true-context rows with 512 true or pseudo singletons, balanced by added label, with identical context positions. "
                         "The true confident control uses eligible labeled early singletons with earlier group-out-of-fold teacher confidence above 0.95. "
                         "No current or historic leaderboard predictions enter training. Fixed 15-column Light classifier for all four student contexts.")
    out = ROOT / "reports/causilo_pseudo_context_d02"
    out.mkdir(exist_ok=True)
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
