"""Estimate the residual log-odds gap between each six-cluster target and its actual support."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_cluster_context_d02.run import BANK, K, LIMIT, OUT as ORIGINAL, distances, metrics
from experiments.lightpfn_d02.run import load_manifest
from scored_context_incumbent import load_four_member

OUT = ROOT / "reports/causilo_cluster_offset_d03"
PENALTY = 10.
CLIP = 1e-7
WEIGHT = .5


def offset(log_odds, labels):
    def score(b):
        return float((expit(log_odds+b)-labels).sum() + PENALTY*b)
    root = brentq(score, -40., 40., xtol=1e-13)
    assert abs(score(root)) < 1e-7
    return root


def corrections(target, support, reference, labels):
    residual = [offset(reference[ix], labels[ix]) for ix in (target, support)]
    prevalence = [offset(np.zeros(len(ix)), labels[ix]) for ix in (target, support)]
    return residual, prevalence


def shifts(x, train, query, tree, y, archived):
    distances_train, assignment = distances(x, train, np.r_[train, query])
    target_assignment, ask_assignment = np.split(assignment, [len(train)])
    np.testing.assert_array_equal(np.argmin(distances_train, axis=1),target_assignment)
    log_odds = logit(np.clip(tree, CLIP, 1-CLIP))
    residual, raw = np.zeros(K), np.zeros(K)
    stats = []
    support_rows = []
    for c in range(K):
        target = np.flatnonzero(target_assignment == c)
        nearest = np.argsort(distances_train[:,c], kind="stable")[:LIMIT]
        selected = np.sort(train[nearest])
        support_rows.append(selected)
        if archived is not None:
            with np.load(ORIGINAL / f"fold{archived}_cluster{c}.npz") as z:
                np.testing.assert_array_equal(z["ask"], query[ask_assignment==c])
                np.testing.assert_array_equal(z["selected"], selected)
        r, p = corrections(target, nearest, log_odds, y[train])
        residual[c], raw[c] = r[0]-r[1], p[0]-p[1]
        stats.append(dict(cluster=c, target=len(target), support=len(nearest),
                          support_in_target=int((target_assignment[nearest]==c).sum()),
                          query=int((ask_assignment==c).sum()), residual_offsets=r, rate_offsets=p,
                          delta_residual=residual[c], delta_rate=raw[c]))
    return ask_assignment, residual, raw, stats, np.array(support_rows)


def overlay(base, delta):
    return expit(logit(np.clip(base, CLIP, 1-CLIP))+WEIGHT*delta)


def main():
    x, y, group, ids = load_manifest()
    match, labels, deployed, known, later = load_four_member()
    np.testing.assert_array_equal(ids,match)
    np.testing.assert_array_equal(y,labels)
    n = len(y)
    base = deployed[:n]
    with np.load(BANK/"design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["group"], group)
        folds, reserved = z["folds"][0], z["reserved"]
    predicted, raw = np.full(n,np.nan), np.full(n,np.nan)
    report = dict(reference=59260190, penalty=PENALTY, weight=WEIGHT, clip=CLIP,
                  method="For each of six train-only centers fit intercept b minimizing summed binary log loss "
                         "plus 10*b*b/2, separately on the assigned region and the 2048 nearest support rows. "
                         "The logit anchor is the logit of the arithmetic mean of two nested out-of-booking "
                         "tree probabilities. Use a constant zero logit anchor for the prevalence-only control. "
                         "Add 0.5 times the difference of intercepts to the scored incumbent.",
                  folds={}, subsets={})
    for k in range(5):
        train = np.flatnonzero(~reserved[:n] & (folds[:n]!=k))
        query = np.flatnonzero(known & (folds[:n]==k))
        with np.load(BANK/f"reserved-raw-80971_{k}_references.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            np.testing.assert_array_equal(train,z["train"])
            np.testing.assert_array_equal(y[train],z["y_train"])
            np.testing.assert_array_equal(query, np.intersect1d(z["query"],np.flatnonzero(known)))
            tree = z["train_scores"].mean(axis=1)
            bank = z["bank"][train]
        assert np.all(np.isfinite(tree)) and not np.isin(group[train],group[query]).any()
        for j in np.unique(bank):
            assert not np.isin(group[train[bank==j]],group[train[bank!=j]]).any()
        clusters, residual, prevalence, stats, _ = shifts(x, train, query, tree, y, k)
        predicted[query], raw[query] = (overlay(base[query],d[clusters]) for d in (residual,prevalence))
        mask = known & (folds[:n]==k)
        report["folds"][str(k)] = dict(clusters=stats, residual=metrics(y,base,predicted,mask),
                                      rate_control=metrics(y,base,raw,mask))
    np.testing.assert_array_equal(np.isfinite(predicted),known)
    np.testing.assert_array_equal(np.isfinite(raw),known)
    for name,mask in [("all", known), ("later", later), ("early", known & ~later)]:
        report["subsets"][name] = dict(residual=metrics(y,base,predicted,mask), rate_control=metrics(y,base,raw,mask),
                                       residual_vs_rate=metrics(y,raw,predicted,mask))
    np.savez_compressed(OUT/"predictions.npz",ids=ids[:n],y=y,base=base,known=known,later=later,
                        folds=folds[:n],residual=predicted,rate_control=raw)
    (OUT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report["subsets"]), flush=True)


if __name__=="__main__":
    with threadpool_limits(2):
        main()
