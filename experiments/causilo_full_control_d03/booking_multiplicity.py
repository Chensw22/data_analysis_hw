"""Measure whether passenger-level fitting overweights multi-passenger bookings."""
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison, load_validation
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_four_member

TAG = "causilo_booking_multiplicity_d03"
OUT = ART / TAG
REPORT = ROOT / "reports" / TAG


def counts(groups, labels):
    _, inverse, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    balanced = 1 + (sizes[inverse] == 1).astype(int)
    shuffled = balanced.copy()
    rng = np.random.default_rng(441)
    for label in (0, 1):
        mask = labels == label
        shuffled[mask] = rng.permutation(balanced[mask])
        assert balanced[mask].sum() == shuffled[mask].sum()
    return balanced, shuffled


def infer(factory, x, y, ids, train, query, multiplicity, path):
    if not path.exists():
        model = factory()
        model.fit(x.iloc[train], y[train], sample_count=multiplicity)
        p = model.predict_proba(x.iloc[query])[:, 1].astype(float)
        assert np.isfinite(p).all() and np.all((p>=0) & (p<=1))
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, train=ids[train], query=ids[query], y=y[train], counts=multiplicity, p=p)
        temp.replace(path)
    with np.load(path) as saved:
        for key, expected in (("train",ids[train]),("query",ids[query]),("y",y[train]),("counts",multiplicity)):
            np.testing.assert_array_equal(saved[key],expected)
        return saved["p"]


def main():
    x, y, groups, ids = load_manifest()
    roster, truth, parent, known, later = load_four_member()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, truth)
    _, unweighted, _, folds = load_validation(ids,y,known)
    n = len(y)
    with np.load(DESIGN / "design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        reserved = design["reserved"][:n]
    factory = model_factory("causilo_full")
    p = np.full(n, np.nan)
    results = dict(reference=59260190, folds={}, method="All training passengers stay in each full four-member Causilo fit. Single-person bookings receive weight two and others one. Compare to a shuffled assignment of the same counts within each training label, preserving exactly both class totals. Add half their log-odds contrast to the released model.",
                   pilot="Stop if both the raw and transferred comparisons are negative in aggregate after two held-booking folds. Run full fit if five-fold transfer improves on the scored model.")
    raw, control = np.full(n,np.nan), np.full(n,np.nan)
    for k in (4,0,1,2,3,"full"):
        train = np.arange(n) if k=="full" else np.flatnonzero(~reserved & (folds!=k))
        query = np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (folds==k))
        assert not np.intersect1d(groups[train],groups[query]).size
        weights, shuffled = counts(groups[train],y[train])
        regional = infer(factory,x,y,ids,train,query,weights,OUT/f"{k}_bookings.npz")
        randomized = infer(factory,x,y,ids,train,query,shuffled,OUT/f"{k}_shuffled.npz")
        held = replay(parent[query],randomized,regional,.5,1e-7)
        if k=="full":
            results["status"] = "full_fit"
            results["changes_on_test"] = int(((held>=.5)!=(parent[query]>=.5)).sum())
        else:
            p[query], raw[query], control[query] = held, regional, randomized
            observed = np.isfinite(p)
            results["folds"][k] = dict(train=len(train), weighted_training_rows=int(weights.sum()),
                weights_changed_by_shuffle=int((weights!=shuffled).sum()), original_vs_weighted=comparison(y[query],unweighted[query],regional),
                shuffled_vs_weighted=comparison(y[query],randomized,regional), transfer=comparison(y[query],parent[query],held))
            results["transfer"] = comparison(y[observed],parent[:n][observed],p[observed])
            results["raw"] = comparison(y[observed],control[observed],raw[observed])
            results["later"] = comparison(y[later],parent[:n][later],p[later])
            if k==3:
                np.testing.assert_array_equal(observed,known)
            if k==0 and max(results["transfer"]["net"],results["raw"]["net"])<0:
                results["status"] = "retired_pilot"
            elif k==3 and results["transfer"]["net"]<=0:
                results["status"] = "retired_five_folds"
        (REPORT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(k,results.get("transfer"),results.get("raw"),flush=True)
        if results.get("status", "").startswith("retired"):
            break


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
