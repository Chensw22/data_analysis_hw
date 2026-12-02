"""Compare a pooled Causilo context with support rows matched on observed spending activity."""
import argparse
import gc
import json
import sys

import numpy as np
from scipy.special import expit, logit
import torch

from run import DESIGN, ROOT, load_manifest, model_factory

sys.path.insert(0, str(ROOT))
from scored_causilo_incumbent import load


def log_odds(p):
    return logit(np.clip(p, .001, .999))


def fit(full):
    fields, y, group, ids = load_manifest()
    n = len(y)
    fees = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall"]
    paid = fields[fees].gt(0).any(axis=1).to_numpy()
    anchor_ids, truth, anchor, known, later = load()
    np.testing.assert_array_equal(anchor_ids, ids)
    np.testing.assert_array_equal(truth, y)
    with np.load(DESIGN / "design.npz") as layout:
        np.testing.assert_array_equal(layout["ids"], ids)
        fold, reserved = layout["folds"][0], layout["reserved"]
    family = "causilo_full" if full else "causilo"
    base_dir = ROOT / "artifacts" / f"{family}_d02"
    with np.load(base_dir / "aligned.npz") as baseline:
        np.testing.assert_array_equal(baseline["ids"], ids)
        pooled = baseline[family]
    factory = model_factory(family)
    torch.set_num_threads(2)
    conditional = np.full(len(ids), np.nan)
    contexts = []
    for k in (4, 0, 1, 2, 3):
        fit_rows = np.flatnonzero(~reserved[:n] & (fold[:n] != k))
        query_rows = np.flatnonzero(fold == k)
        with np.load(base_dir / f"fold{k}.npz") as source:
            np.testing.assert_array_equal(source["ids"], ids[query_rows])
            np.testing.assert_array_equal(source["train"], fit_rows)
        assert not np.isin(group[fit_rows], group[query_rows]).any()
        for cohort in (False, True):
            train = fit_rows[paid[fit_rows] == cohort]
            query = query_rows[paid[query_rows] == cohort]
            model = factory()
            model.fit(fields.iloc[train], y[train])
            conditional[query] = model.predict_proba(fields.iloc[query])[:, 1]
            contexts.append(dict(fold=k, paid=cohort, train=len(train), query=len(query),
                                 context_limit=model.max_context))
            del model
            gc.collect()
        labeled = query_rows[query_rows < n]
        gains = ((conditional[labeled] >= .5) == y[labeled]).sum() - ((pooled[labeled] >= .5) == y[labeled]).sum()
        print("finished fold", k, "net vs pooled", gains, flush=True)
    assert np.isfinite(conditional).all()
    new = expit(log_odds(anchor) + .5 * (log_odds(conditional) - log_odds(pooled)))
    measures = {}
    for name, (a, b) in {"standalone": (pooled, conditional), "incumbent_increment": (anchor, new)}.items():
        changed = (a >= .5) != (b >= .5)
        wrong = (a[:n] >= .5) != y
        scopes = dict(early=known & ~later, later=later, all=known, no_positive=known & ~paid[:n],
                      positive=known & paid[:n])
        measures[name] = {key: dict(rows=int(mask.sum()),
                                    fixed=int((mask & changed[:n] & wrong).sum()),
                                    harmed=int((mask & changed[:n] & ~wrong).sum()))
                          for key, mask in scopes.items()}
        measures[name]["test_changes_with_reserved_context"] = int(changed[n:].sum())
    report = dict(reference=59254610, model=family, regimes="Any observed positive bill vs none, matching base model, 15 features, and seed.",
                  transfer="Half of the conditional-minus-pooled log odds added to the scored incumbent. Test increments here use early support only.",
                  contexts=contexts, results=measures)
    stem = "causilo_spending_context_full" if full else "causilo_spending_context"
    output = ROOT / "reports/rank_first" / f"{stem}.json"
    output.write_text(json.dumps(report, indent=2) + "\n")
    np.savez_compressed(ROOT / "artifacts" / f"{stem}.npz", ids=ids, pooled=pooled,
                        conditional=conditional, anchor=anchor, revised=new)
    print(json.dumps(measures), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true")
    fit(parser.parse_args().full)
