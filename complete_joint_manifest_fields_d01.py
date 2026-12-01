"""Marginalize over compatible whole-row donors for incomplete passenger records."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_geographic_repairs_by_passenger_d01 import RESIDUAL, INTERACTION, QUEUE, QUEUE_TAGS, TAGS as GEO_TAGS, stable
from blind_neural_kernel_benchmark_d01 import allocation
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_complete_joint_manifest_fields'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/complete_joint_manifest_fields_d01.json'
TAGS = ('joint-missing-19079', 'joint-missing-57713', 'contiguous')
CATEGORICAL = ('HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'deck', 'side')
NUMERIC = ('Age', 'room', *FEES)


def manifest(frame):
    cabin = frame.Cabin.str.split('/', expand=True)
    prepared = frame.assign(deck=cabin[0], side=cabin[2], room=pd.to_numeric(cabin[1]))
    categories = [pd.factorize(prepared[name], sort=True) for name in CATEGORICAL]
    encoded = np.column_stack([np.where(code < 0, np.nan, code) for code, _ in categories])
    numeric = prepared[list(NUMERIC)].to_numpy(float)
    numeric[:, 2:] = np.log1p(numeric[:, 2:])
    return np.column_stack([encoded, numeric]), [len(options) for _, options in categories]


def features(raw, levels, companion):
    indicators = [raw[:, j,None] == np.arange(width) for j,width in enumerate(levels)]
    amounts = np.nan_to_num(np.expm1(raw[:, -5:]), nan=0.)
    total = amounts.sum(1)
    relative = amounts / np.maximum(total,1)[:,None]
    return np.column_stack([*indicators, raw[:,len(levels):], np.isnan(raw), np.log1p(total),
                            (amounts>0).sum(1), relative, companion])


def donor_rows(raw, groups, companion, t, q, absent, seed):
    # Find similar observed people while leaving the whole missing block free to vary.
    cat_count = len(CATEGORICAL)
    cat = np.flatnonzero(~absent[:cat_count])
    num = np.flatnonzero(~absent[cat_count:]) + cat_count
    donors = t[np.isfinite(raw[t]).all(1)]
    context_scale = np.maximum(companion[t].std(0),.15)
    context = companion / context_scale / np.sqrt(companion.shape[1])
    observed = np.isfinite(raw[:,num])
    scale = np.maximum(np.nanstd(raw[t][:,num],axis=0), .25)
    qn = np.nan_to_num(raw[q][:,num]/scale)
    tn = raw[donors][:,num]/scale
    dist = cdist(qn,tn,'sqeuclidean')
    # Missingness pattern is constant on q and all donors are complete.
    assert observed[q].all()
    for j in cat:
        dist += 1.5 * (raw[q,j,None] != raw[donors,j])
    dist += .25 * cdist(context[q],context[donors],'sqeuclidean')
    rng = np.random.default_rng(seed)
    preferred = np.empty((len(q),16),int)
    global_donor = rng.choice(donors,size=(len(q),16),replace=True)
    weights = np.empty_like(preferred,float)
    for i, row in enumerate(dist):
        nearest = np.argsort(row,kind='stable')
        _, pos = np.unique(groups[donors[nearest]],return_index=True)
        pick = nearest[np.sort(pos)[:preferred.shape[1]]]
        preferred[i] = donors[pick]
        d = row[pick]-row[pick[0]]
        weights[i] = softmax(-d/max(d[-1],.3))
    assert not np.isin(groups[t],groups[q]).any()
    return preferred, global_donor, weights


def complete(raw, companion, levels, groups, train, query, missing, model, seed):
    scores = np.full((len(query),3),np.nan)
    for pattern in np.unique(missing,axis=0):
        idx = np.flatnonzero((missing==pattern).all(1))
        q = query[idx]
        if not pattern.any():
            continue
        donor, placebo, weights = donor_rows(raw,groups,companion,train,q,pattern,seed)
        # Only values selected by the real or simulated missing pattern are replaced.
        def predict(values):
            copies = np.repeat(raw[q,None,:],values.shape[1],axis=1)
            copies[:,:,pattern] = raw[values][:,:,pattern]
            np.testing.assert_array_equal(copies[:,:,~pattern],
                np.broadcast_to(raw[q][:,None,~pattern],copies[:,:,~pattern].shape))
            x = features(copies.reshape(-1,raw.shape[1]),levels,companion[np.repeat(q,values.shape[1])])
            return model.predict_proba(x)[:,1].reshape(len(q),values.shape[1])
        matched = predict(donor)
        alternatives = predict(placebo)
        scores[idx] = np.c_[matched[:,0],(matched*weights).sum(1),alternatives.mean(1)]
    return scores


def run():
    ids, y, parent, known, later, shared, _ = load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    raw, levels=manifest(frame)
    companion=matrices(frame)[-1]
    missing=~np.isfinite(raw)
    incomplete=missing.any(1)
    billing_missing=missing[:,-5:].any(1)
    with np.load(PANEL/'aligned.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        np.testing.assert_array_equal(parent,archive['parent'])
        quiet=archive['previous'] & archive['unchallenged']
    tested_geography = [
        (RESIDUAL,GEO_TAGS,'within_track'),(RESIDUAL,GEO_TAGS,'new_aligned'),
        (QUEUE,QUEUE_TAGS,'changed_only_actual'),(INTERACTION,GEO_TAGS,'interaction_new')]
    for path,tags,key in tested_geography:
        quiet &= ~stable(path,tags,key,ids,y)
    wrong=parent[:n]!=y
    eligible=~np.isin(groups[:n],np.unique(groups[:n][later]))
    def stats(flag):
        scopes=dict(all=known,common=known&shared[:n],persistent=known&quiet[:n],
                    missing_receipt=known&billing_missing[:n],late=known&later)
        return {key:count(flag[:n],m,wrong) for key,m in scopes.items()} | {'test':int(flag[n:].sum())}
    results={}
    masks=[]
    OUT.mkdir(exist_ok=True)
    x=features(raw,levels,companion)
    for tag in TAGS:
        fold=groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        scores=np.full((len(ids),4),np.nan)
        validation=np.zeros((4,4),int)
        for k in range(4):
            train=np.flatnonzero((fold[:n]!=k)&eligible)
            query=np.flatnonzero((fold==k)&incomplete)
            clean=train[~incomplete[train]]
            full=boost().fit(x[clean],y[clean])
            ordinary=boost().fit(x[train],y[train])
            scores[query,0]=ordinary.predict_proba(x[query])[:,1]
            scores[query,1:]=complete(raw,companion,levels,groups,train,query,missing[query],full,57619+k)
            # Artificially hide a real field pattern on complete labeled query rows.
            # This checks recoverability separately from whether original gaps were random.
            rng=np.random.default_rng(58199+k)
            visible=np.flatnonzero((fold[:n]==k)&~incomplete[:n]&known)
            visible=rng.choice(visible,min(420,len(visible)),replace=False)
            patterns=missing[rng.choice(train[incomplete[train]],len(visible),replace=True)]
            damaged=raw[visible].copy()
            damaged[patterns]=np.nan
            completion=complete(raw,companion,levels,groups,train,visible,patterns,full,83911+k)
            artifact=ordinary.predict_proba(features(damaged,levels,companion[visible]))[:,1]
            complete_prediction=full.predict_proba(x[visible])[:,1]
            correct=np.c_[complete_prediction,artifact,completion[:,1],completion[:,2]]>=.5
            validation[k]=np.sum(correct==y[visible,None],axis=0)
        assert np.isfinite(scores[incomplete]).all()
        ordinary,nearest,multiple,unconditional=((scores>=.5)!=parent[:,None]).T
        rules=dict(joint=incomplete&multiple, distinct=incomplete&multiple&~ordinary&~unconditional,
                   stable_donors=incomplete&multiple&nearest&~ordinary&~unconditional)
        masks.append(rules)
        matched=known&incomplete[:n]
        results[tag]=dict(actions={key:stats(v) for key,v in rules.items()},
                           natural_correct=((scores[:n][matched]>=.5)==y[matched,None]).sum(0).tolist(),
                           masked_correct_by_fold=validation.tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,**rules)
    results['repeated']={key:stats(np.stack([m[key] for m in masks]).sum(0)>=2) for key in masks[0]}
    report=dict(reference=59194640, population=dict(incomplete=stats(incomplete),bill_missing=stats(billing_missing),
                no_missing=stats(~incomplete)), results=results,
        masked_comparison=['observed_complete','masked_native','matched_donors','random_donors'], method=
        'Train a native missing-value model and a complete-record model on other earlier bookings. Preserve all '
        'known fields while plugging a joint missing block from 16 passenger donors in different bookings. '
        'Choose donors with observed registration, age, cabin and charges plus companion summaries, never outcomes. '
        'Control uses independently sampled complete donors. Artificial masking uses actual observed missingness '
        'patterns from other bookings. Shared and persistent masks come from frozen release replays.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['population'],results['repeated'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
