"""Infer transport via the conditional probability of the observed FoodCourt/Spa assignment."""
import argparse
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch

from run import DESIGN, ROOT, load_manifest, model_factory
sys.path.insert(0, str(ROOT))
from scored_context_incumbent import load


def describe(x):
    food, spa = x.FoodCourt, x.Spa
    eligible = (food.notna() & spa.notna() & food.ne(spa)).to_numpy()
    identity = food.gt(spa).to_numpy(int)
    blind = x.drop(columns=["FoodCourt", "Spa"]).copy()
    blind["LargerCharge"] = np.maximum(food, spa)
    blind["SmallerCharge"] = np.minimum(food, spa)
    return blind, identity, eligible


def odds(p):
    return logit(np.clip(p, 1.e-4, 1 - 1.e-4))


def fit_models(raw, y, train, query, factory):
    blind, identity, _ = describe(raw)
    expressed = blind.assign(LargerChargeIsFood=identity.astype(float))
    model = factory()
    model.fit(expressed.iloc[train], y[train])
    direct = model.predict_proba(expressed.iloc[query])[:, 1]
    model.fit(blind.iloc[train], y[train])
    prior = model.predict_proba(blind.iloc[query])[:, 1]

    # Only the training rows receive observed Transported; both query hypotheses are scored.
    inverse_train = blind.iloc[train].assign(OutcomeHypothesis=y[train].astype(float))
    model.fit(inverse_train, identity[train])
    hypotheses = pd.concat([blind.iloc[query].assign(OutcomeHypothesis=float(c)) for c in (0, 1)], ignore_index=True)
    identity0, identity1 = np.split(model.predict_proba(hypotheses)[:, 1].clip(1.e-4, 1-1.e-4), 2)
    observed = identity[query].astype(bool)
    evidence = np.log(np.where(observed, identity1, 1-identity1)) - np.log(np.where(observed, identity0, 1-identity0))
    return direct, prior, evidence


def compare(before, after, y):
    right = (after >= .5) == y
    changed = (after >= .5) != (before >= .5)
    return dict(n=len(y), correct=int(right.sum()), fixed=int((changed & right).sum()),
                harmed=int((changed & ~right).sum()),
                log_loss=float(-np.log(np.clip(np.where(y, after, 1-after), 1.e-8, 1.)).mean()))


def run(all_folds):
    torch.set_num_threads(2)
    raw, y, groups, ids = load_manifest()
    ids_ref, truth, incumbent, known, later = load()
    np.testing.assert_array_equal(ids, ids_ref)
    np.testing.assert_array_equal(y, truth)
    n = len(y)
    _, _, applicable = describe(raw)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        folds, reserved = z["folds"][0], z["reserved"]
    factory = model_factory("causilo")
    cache = ROOT / "artifacts/causilo_bill_identity_d02"
    cache.mkdir(exist_ok=True)
    report = ROOT / "reports/causilo_bill_identity_d02"
    report.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256((ROOT / "experiments/lightpfn_d02/causilo_bill_identity.py").read_bytes()).hexdigest()
    results = {}
    for k in ((4, 0, 1, 2, 3) if all_folds else (4, 0)):
        train = np.flatnonzero(applicable[:n] & ~reserved[:n] & (folds[:n] != k))
        query = np.flatnonzero(applicable[:n] & known & (folds[:n] == k))
        assert not np.intersect1d(groups[train], groups[query]).size
        assert not np.intersect1d(groups[train], groups[:n][later]).size
        path = cache / f"fold{k}.npz"
        if not path.exists():
            direct, prior, evidence = fit_models(raw, y, train, query, factory)
            np.savez_compressed(path, train=train, query=query, ids=ids[query], direct=direct, prior=prior,
                                evidence=evidence, fingerprint=fingerprint)
        with np.load(path) as saved:
            np.testing.assert_array_equal(train, saved["train"])
            np.testing.assert_array_equal(ids[query], saved["ids"])
            assert fingerprint == str(saved["fingerprint"])
            direct, prior, evidence = (saved[tag] for tag in ("direct", "prior", "evidence"))
        reconstructed = expit(odds(prior) + evidence)
        parent = incumbent[query]
        increment = expit(odds(parent) + .5 * (odds(reconstructed)-odds(direct)))
        results[k] = {name: compare(b, a, y[query]) for name, (b, a) in
                      {"prior": (direct, prior), "discriminative": (direct, direct),
                       "bayes": (direct, reconstructed), "incumbent": (parent, parent),
                       "half_increment": (parent, increment)}.items()}
        print(k, json.dumps(results[k]), flush=True)
    info = dict(reference=59257434, train_applicable=int(applicable[:n].sum()), test_applicable=int(applicable[n:].sum()),
                design="For two unequal observed charges, retain their unordered amounts and other passenger data. "
                       "Use a Causilo prior on the unordered row and the likelihood for which service got the larger bill under "
                       "each hypothesized transport outcome. Compare with a discriminative Causilo using exactly the same "
                       "training passengers, fields and observed charge assignment. Test a prespecified one-half odds adjustment.",
                folds=results)
    suffix = "all" if all_folds else "pilot"
    (report / f"{suffix}.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true")
    run(parser.parse_args().all)
