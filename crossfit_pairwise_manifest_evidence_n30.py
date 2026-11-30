"""Train a discriminative classifier with honest class-conditional evidence for every field pair."""
import json

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from average_manifest_dependence_trees_n30 import estimate, fields
from four_tied_releases_n30 import data
from locate_unrecovered_passengers_n30 import inventory
from paired_view_interactions_n28 import matrices
from route_consensus_age_receipt_n30 import membership

OUT = ART / 'nov30_crossfit_pairwise_manifest_evidence'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/crossfit_pairwise_manifest_evidence_n30.json'


def encode(x, sizes, y, train, q):
    fits = [estimate(x[train[y[train] == label]], sizes) for label in (False, True)]
    m0, p0, _ = fits[0]
    m1, p1, _ = fits[1]
    marginal = [np.log((one/zero)[x[q, j]]) for j, (one, zero) in enumerate(zip(m1, m0))]
    interactions = [np.log((p1[i,j]/p0[i,j])[x[q,i], x[q,j]]) for i,j in p0]
    return np.column_stack(marginal + interactions)


def fit(x, sizes, raw, y, groups, t, q):
    assert not np.isin(groups[t], groups[q]).any()
    assembled = np.empty((len(t), x.shape[1]*(x.shape[1]+1)//2))
    on_queries = []
    partitions = GroupKFold(4, shuffle=True, random_state=30197)
    for train, held in partitions.split(t, groups=groups[t]):
        assert not np.isin(groups[t[train]], groups[t[held]]).any()
        features = encode(x, sizes, y, t[train], np.r_[t[held], q])
        assembled[held] = features[:len(held)]
        on_queries.append(features[len(held):])
    plain = tree().fit(raw[t], y[t]).predict(raw[q], raw_score=True)
    def predict(include_raw):
        augmented = np.c_[raw[t], assembled] if include_raw else assembled
        classifier = tree().fit(augmented, y[t])
        def apply(v):
            test = np.c_[raw[q], v] if include_raw else v
            return classifier.predict(test, raw_score=True)
        return np.mean([apply(v) for v in on_queries], axis=0)
    return np.column_stack([plain, predict(False), predict(True)])


def run():
    frame, y, _, ids, folds, confidence, base, masks, _, same = data()
    n = len(y)
    x = fields(frame)
    raw = np.column_stack(matrices(frame))
    sizes = x.max(0)+1
    group = frame.PassengerId.str[:4].to_numpy()
    b = base['random']
    agree = same['random'] & same['ordered'] & (b == base['ordered'])
    silent, recovered = inventory(frame, y, ids, folds, confidence, base)
    persistent = silent & ~recovered & agree[:n]
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    slices = dict(all=masks['random']['all'], later_orders=masks['random']['new_orders'],
                  persistent=persistent, zero_false_positive=persistent & ~paid[:n] & b[:n],
                  paid_false_negative=persistent & paid[:n] & ~b[:n])
    extra = np.empty(n, int)
    seed = 30617
    for k, (_, h) in enumerate(GroupKFold(8, shuffle=True, random_state=seed).split(x[:n], groups=group[:n])):
        extra[h] = k
    OUT.mkdir(exist_ok=True)
    votes = {}
    for tag, fold in dict(**folds, **{str(seed):extra}).items():
        test_fold = membership(group[n:], tag, group[:n], fold)
        scores = np.full((len(ids),3), np.nan)
        for k in range(8):
            t = np.flatnonzero(fold != k)
            q = np.r_[np.flatnonzero(fold == k), n + np.flatnonzero(test_fold == k)]
            path = OUT / f'{tag}_{k}.npz'
            if not path.exists():
                scores[q] = fit(x, sizes, raw, y, group, t, q)
                np.savez_compressed(path, ids=ids[q], t=t, labels=y[t], scores=scores[q])
            with np.load(path) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],v)
                scores[q] = z['scores']
        assert np.isfinite(scores).all()
        direct, pairs, augmented = (scores*np.where(b,-1.,1.)[:,None]).T
        supported = (pairs>0) & (augmented>0)
        votes[tag] = dict(pairs=agree & (pairs>0), augmented=agree & (augmented>0),
                          both=agree & supported, reverse_direct=agree & supported & (direct<=0),
                          corroborate_direct=agree & supported & (direct>0),
                          paired_increment=agree & supported & (np.minimum(pairs,augmented)-direct>confidence))
    votes['majority'] = {k:np.stack([v[k] for v in votes.values()]).sum(0)>=2 for k in votes['random']}
    def measure(flag):
        return dict(**{s:count(flag[:n],m,y!=b[:n]) for s,m in slices.items()},test=int(flag[n:].sum()))
    report = {tag:{key:measure(v) for key,v in plan.items()} for tag,plan in votes.items()}
    report['method'] = ('Within each outer training partition estimate marginal label likelihoods and all 91 pairwise '
                        'interaction likelihood ratios on four inner booking partitions. Only held-out encodings train '
                        'the two second-stage models. For queries average their logits over the four inner codebooks. '
                        'Compare evidence alone, raw passenger features plus evidence, and raw features alone.')
    REPORT.write_text(json.dumps(report, indent=2)+'\n')
    print(report['majority'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
