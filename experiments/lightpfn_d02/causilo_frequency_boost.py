"""Measure whether repeating cross-fitted training mistakes improves in-context predictions."""
import argparse
import json
import sys

import numpy as np
from scipy.special import expit, logit
import torch

from run import DESIGN, ROOT, load_manifest, model_factory
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load_cluster


def compare(a, b, y):
    correct = (b >= .5) == y
    changed = (a >= .5) != (b >= .5)
    return dict(rows=len(y), correct=int(correct.sum()), fixed=int((changed & correct).sum()),
                harmed=int((changed & ~correct).sum()),
                log_loss=float(-np.log(np.where(y, b, 1-b).clip(1.e-8)).mean()))


def counts(y, risk, paid, seed):
    error = (risk >= .5) != y
    real = 1 + error.astype(int)
    permutation = np.random.default_rng(seed)
    control = real.copy()
    for label in (0, 1):
        for payment in (False, True):
            sel = (y == label) & (paid == payment)
            control[sel] = permutation.permutation(real[sel])
            assert real[sel].sum() == control[sel].sum()
    return {"uniform": np.ones(len(y), int), "hard": real, "matched": control}


def run(all_folds):
    torch.set_num_threads(2)
    factory = model_factory("causilo")
    from causilo.v1_5.data.context_sampling import sample_context_rows
    x, y, group, ids = load_manifest()
    n = len(y)
    roster, truth, parent, known, later = load_cluster()
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(truth, y)
    bills = ["FoodCourt", "RoomService", "Spa", "ShoppingMall", "VRDeck"]
    paid = x[bills].gt(0).any(axis=1).to_numpy()
    cache = ROOT / "artifacts/causilo_frequency_boost_d02"
    cache.mkdir(exist_ok=True)
    report = ROOT / "reports/causilo_frequency_boost_d02"
    report.mkdir(exist_ok=True)
    with np.load(DESIGN / "design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        fold, held = design["folds"][0], design["reserved"]
    results = {}
    for k in ((4, 0, 1, 2, 3) if all_folds else (4, 0)):
        with np.load(DESIGN / f"reserved-raw-80971_{k}_references.npz") as ref:
            np.testing.assert_array_equal(ids, ref["ids"])
            train, bank, side = (ref[key] for key in ("train", "bank", "train_scores"))
            np.testing.assert_array_equal(train, np.flatnonzero(~held[:n] & (fold[:n] != k)))
            np.testing.assert_array_equal(y[train], ref["y_train"])
            assert side.shape == (len(train), 2) and np.isfinite(side).all()
            split = bank[train]
            for block in np.unique(split):
                assert not np.isin(group[train[split == block]], group[train[split != block]]).any()
        query = np.flatnonzero(known & (fold[:n] == k))
        select = sample_context_rows(len(train), 2048, seed=441, member_index=0, labels=y[train])
        source = train[select]
        assert len(source) == 2048 and not np.isin(group[source], group[np.r_[query, np.flatnonzero(later)]]).any()
        balanced = counts(y[source], side[select].mean(axis=1), paid[source], 9154 + k)
        scores = {}
        for tag, frequency in balanced.items():
            path = cache / f"fold{k}_{tag}.npz"
            if not path.exists():
                model = factory()
                model.fit(x.iloc[source], y[source], sample_count=frequency)
                p = model.predict_proba(x.iloc[query])[:, 1]
                np.savez_compressed(path, train=source, counts=frequency, ids=ids[query], p=p)
                del model
            with np.load(path) as z:
                np.testing.assert_array_equal(z["ids"], ids[query])
                np.testing.assert_array_equal(z["train"], source)
                np.testing.assert_array_equal(z["counts"], frequency)
                scores[tag] = z["p"]
        before = parent[query]
        def odds(p):
            return logit(p.clip(1.e-6, 1.-1.e-6))
        controlled = expit(odds(before) + .5 * (odds(scores["hard"]) - odds(scores["matched"])))
        unadjusted = expit(odds(before) + .5 * (odds(scores["hard"]) - odds(scores["uniform"])))
        results[k] = dict(extra_demonstrations=int(balanced["hard"].sum()-len(source)),
                          uniform=compare(scores["uniform"], scores["uniform"], y[query]),
                          hard_vs_uniform=compare(scores["uniform"], scores["hard"], y[query]),
                          hard_vs_matched=compare(scores["matched"], scores["hard"], y[query]),
                          half_raw=compare(before, unadjusted, y[query]), half_controlled=compare(before, controlled, y[query]))
        print(k, results[k], flush=True)
    name = "all" if all_folds else "pilot"
    (report / f"{name}.json").write_text(json.dumps(dict(reference=59258194,
            design="Same fixed 2,048 eligible support passengers, integer frequency counts. A training passenger gets a second "
                   "demonstration if the mean of two inner out-of-booking tree probabilities misclassifies them. The control "
                   "permutes the frequency within outcome and payment status. Labels in the outer query never define weights.",
            results=results), indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args().all)
