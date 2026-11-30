"""Transport spend evidence from single-family purchasers to passengers with both service families."""
import json

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from competing_manifest_triggers_n30 import OUT as TRIGGERS, decisions
from intersect_manifest_triggers_n30 import prior_votes
from joint_booking_interactions_n30 import OUT as BOOKING
from joint_split_search_n30 import OUT as SEARCH
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT = ART/'nov30_transfer_exclusive_service_receipts'
REPORT = ROOT/'reports/nov23_matched_learning_curve/transfer_exclusive_service_receipts_n30.json'
FAMILIES = [[0, 3, 4], [1, 2]]


def design(frame):
    reg, bill, cabin, party = matrices(frame)
    fee = frame[FEES].to_numpy()
    context = np.c_[reg, cabin, party]
    views, active = [], []
    for cols in FAMILIES:
        v = fee[:, cols]
        observed = np.nan_to_num(v)
        total = observed.sum(1)
        views.append(np.c_[context, np.isnan(v), v>0, np.log1p(observed),
                           np.log1p(total), observed/total.clip(1)[:,None]])
        active.append(total>0)
    return np.c_[context, bill], views, np.column_stack(active)


def estimate(x, y, rows, query, weights=None):
    learner = tree().set_params(n_estimators=95, num_leaves=9, min_child_samples=20)
    learner.fit(x[rows], y[rows], sample_weight=weights)
    return learner.predict(x[query], raw_score=True)


def blend(prior, cols, labels, nc):
    values = np.column_stack([prior, *cols])
    a = values[:nc]
    z = (values-a.mean(0))/a.std(0).clip(.2)
    model = LogisticRegression(C=.8, max_iter=400).fit(z[:nc], labels)
    return model.decision_function(z[nc:])


def relations(values):
    a, b = values.T
    return np.c_[a, b, np.minimum(a,b), np.maximum(a,b), a.clip(-5,5)*b.clip(-5,5)]


def fit(manifest, views, active, y, g, t, q):
    assert not np.isin(g[t], g[q]).any()
    fit_scores = []
    mixed = active.all(1)
    for left, right in GroupKFold(2, shuffle=True, random_state=39407).split(t, groups=g[t]):
        grow, cal = t[left], t[right]
        cal = cal[mixed[cal]]
        both = grow[mixed[grow]]
        query = np.r_[cal, q]
        assert not np.isin(g[grow], g[query]).any()
        assert not np.isin(g[cal], g[q]).any()
        prior = estimate(manifest, y, both, query)
        plain, exclusive, adjusted = [], [], []
        for k, x in enumerate(views):
            single = grow[active[grow,k] & ~mixed[grow]]
            participants = np.r_[single,both]
            # Ratio of target/source covariate densities in the view actually available
            # to a single-family donor; equal total weight in the downstream outcome fit.
            propensity = LogisticRegression(C=.5, max_iter=400)
            z = (x-x[participants].mean(0))/x[participants].std(0).clip(.2)
            propensity.fit(z[participants], mixed[participants])
            weights = np.exp(propensity.decision_function(z[single]).clip(-8,8))*len(single)/len(both)
            weights = weights.clip(.125,8)
            weights /= weights.mean()
            plain.append(estimate(x, y, both, query))
            exclusive.append(estimate(x, y, single, query))
            adjusted.append(estimate(x, y, single, query, weights))
        na, src, adj = [relations(np.column_stack(v)) for v in (plain,exclusive,adjusted)]
        # Both source treatments additionally receive the same two native mixed-receipt views.
        specs = [[], [na], [na,src], [na,adj]]
        scores = [blend(prior, extra, y[cal], len(cal)) for extra in specs]
        fit_scores.append(np.column_stack(scores))
    return np.stack(fit_scores,axis=1)


def remaining(f,y,ids,folds,base,conf,blind):
    _, old = opinion_panels(f,y,ids,folds,base,blind,f[FEES].gt(0).any(axis=1).to_numpy())
    n = len(y)
    quiet = blind[:n] & ~old[0][:n].any(1) & ~old[1][:n].any(1)
    votes = []
    for tag,fold in folds.items():
        raw = restore(TRIGGERS.name,tag,fold,ids,y,np.ones(len(ids),bool))
        votes.append(np.column_stack([prior_votes(f,fold,tag,ids,y,base[tag]),
                                      decisions(raw,base[tag],conf)['both_directions']])[:n])
    return quiet & ~(votes[0]&votes[1]).any(1)


def run():
    f,y,_,ids,folds,conf,base,masks,_,same = data()
    n = len(y)
    manifest, views, active = design(f)
    mixed = active.all(1)
    g = f.PassengerId.str[:4].to_numpy()
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        focus = remaining(f,y,ids,folds,base,conf,z['blind'])
    focus &= mixed[:n] & ~base['random'][:n]
    assert focus.sum()==2221 and y[focus].sum()==199
    OUT.mkdir(exist_ok=True)
    plans, report = {}, {}
    index = pd.Index(ids)
    for tag,fold in folds.items():
        score = np.full((len(ids),2,4),np.nan)
        for k in range(8):
            train = np.flatnonzero((fold!=k) & active[:n].any(1))
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                potential = index.get_indexer(z['ids'])
                np.testing.assert_array_equal(potential[potential<n],np.flatnonzero(fold==k))
                assert (potential>=0).all()
                seek = potential[mixed[potential]]
            path = OUT/f'{tag}_{k}.npz'
            if not path.exists():
                raw = fit(manifest,views,active,y,g,train,seek)
                np.savez_compressed(path,ids=ids[seek],t=train,labels=y[train],scores=raw)
            with np.load(path) as z:
                for key,v in [('ids',ids[seek]),('t',train),('labels',y[train])]:
                    np.testing.assert_array_equal(z[key],v)
                score[seek] = z['scores']
        assert np.isfinite(score[mixed]).all()
        source = score.mean(1)
        prior, native, direct, weighted = source.T
        eligible = mixed & same[tag] & ~base[tag]
        flags = dict(direct_source=direct>0,weighted_source=weighted>0,both_sources=(direct>0)&(weighted>0),
                     transfer_crossing=(direct>0)&(weighted>0)&(native<=0)&(prior<=0),
                     adjusted_crossing=(weighted>0)&(direct<=0)&(native<=0),
                     beyond_margin=(np.minimum(direct,weighted)>0)&(np.minimum(direct,weighted)-native>conf),
                     two_fits=(score[:,:,2:]>0).all(axis=(1,2)))
        plans[tag] = {k:v&eligible for k,v in flags.items()}
        rows = np.flatnonzero(mixed[:n] & masks[tag]['all'])
        report[tag] = dict(accuracy=((source[rows]>0)==y[rows,None]).mean(0).tolist(),
                           loss=(np.logaddexp(0,source[rows])-y[rows,None]*source[rows]).mean(0).tolist())
    plans['repeat'] = {k:v&plans['ordered'][k] for k,v in plans['random'].items()}
    for tag,flags in plans.items():
        parent_tag = 'random' if tag=='repeat' else tag
        wrong = base[parent_tag][:n]!=y
        report.setdefault(tag,{})['rules'] = {
            k:dict(all=count(v[:n],masks[parent_tag]['all'],wrong),
                   new_orders=count(v[:n],masks[parent_tag]['new_orders'],wrong),
                   population_199=count(v[:n],focus,wrong),test=int(v[n:].sum())) for k,v in flags.items()}
        print(tag, report[tag], flush=True)
    report['method'] = ('Transfer labeled personal-only and retail-only bills into mixed-family receipts. Each expert sees '
                        'only its own family plus common manifest fields. Compare growing these experts on mixed passengers '
                        'or single-family passengers, with and without clipped density-ratio weighting by observed source '
                        'membership. Calibrate expert relations jointly with a native mixed-receipt model on disjoint '
                        'orders; swap the fit and calibration banks. Two growing protocols assign unlabeled test bookings '
                        'to held folds as well. Direct flags target only historically negative mixed receipts. The 199 '
                        'historically missed and 2022 otherwise-correct controls are used solely for reporting.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
