"""Learn to distinguish rare outcomes from matched controls within two large receipt populations."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from joint_booking_interactions_n30 import OUT as BOOKING
from joint_split_search_n30 import OUT as SEARCH
from map_broad_rescue_overlap_n30 import opinion_panels
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT=ART/'nov30_distinguish_two_receipt_exceptions'
REPORT=ROOT/'reports/nov23_matched_learning_curve/distinguish_two_receipt_exceptions_n30.json'


def choices(x, positive, negative, groups, rng, matched):
    # Sample one representative per negative booking before matching, and exclude the focal order.
    candidates=rng.permutation(negative)
    _,first=np.unique(groups[candidates],return_index=True)
    candidates=candidates[first]
    if matched:
        distances=NearestNeighbors(n_neighbors=17).fit(x[candidates])
        neighbors=candidates[distances.kneighbors(x[positive],return_distance=False)]
    else:
        neighbors=np.stack([rng.choice(candidates,17,replace=False) for _ in positive])
    controls=np.stack([rng.choice(row[groups[row]!=groups[i]],7,replace=False)
                       for i,row in zip(positive,neighbors,strict=True)])
    assert not (groups[positive,None]==groups[controls]).any()
    return np.column_stack([positive,controls])


def rank(features, sets, query):
    within=features[sets]-features[sets[:,:1]]
    def objective(w):
        score=within@w
        loss=logsumexp(score,axis=1).sum()+3*w@w
        derivative=(softmax(score,axis=1)[:,:,None]*within).sum(axis=(0,1))+6*w
        return loss,derivative
    result=minimize(objective,np.zeros(features.shape[1]),jac=True,method='L-BFGS-B',
                    options=dict(maxiter=220,ftol=2e-8))
    if not result.success:
        raise RuntimeError(result.message)
    return features[query]@result.x


def fit(manifest, y, groups, t, q):
    assert not np.isin(groups[t],groups[q]).any()
    result=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=38521).split(t,groups=groups[t]):
        grow,cal=t[a],t[b]
        ix=np.r_[cal,q]
        x=((manifest-manifest[grow].mean(0))/manifest[grow].std(0).clip(.15)).clip(-6,6)
        gen=np.random.default_rng(38537)
        projection=gen.normal(size=(x.shape[1],64))/np.sqrt(x.shape[1])
        features=np.c_[x,np.tanh(x@projection+gen.uniform(-1,1,64))]
        p=grow[y[grow]]
        c=grow[~y[grow]]
        alternative=[rank(features,choices(x,p,c,groups,np.random.default_rng(38551),mode),ix)
                     for mode in (False,True)]
        baseline=tree().fit(manifest[grow],y[grow]).predict(manifest[ix],raw_score=True)
        scores=[]
        for extra in ([],[alternative[0]],[alternative[1]],[alternative[0],alternative[1]]):
            vals=np.column_stack([baseline,*extra])
            scaler=vals[:len(cal)]
            vals=(vals-scaler.mean(0))/scaler.std(0).clip(.2)
            mod=LogisticRegression(C=.6,max_iter=450).fit(vals[:len(cal)],y[cal])
            scores.append(mod.decision_function(vals[len(cal):]))
        result.append(np.column_stack(scores))
    return np.stack(result,axis=1)


def run():
    f,y,_,ids,folds,conf,base,masks,_,same=data()
    n=len(y)
    groups=f.PassengerId.str[:4].to_numpy()
    paid=f[FEES].gt(0).to_numpy()
    zero=~paid.any(1)&f[FEES].notna().all(axis=1).to_numpy()
    mixed=paid[:,[0,3,4]].any(1)&paid[:,[1,2]].any(1)
    domains=np.column_stack([zero,mixed])
    assert not (zero&mixed).any()
    features=np.column_stack(matrices(f))
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind=z['blind']
    _,panel=opinion_panels(f,y,ids,folds,base,blind,paid.any(1))
    silent=blind[:n]&~panel[0][:n].any(1)&~panel[1][:n].any(1)
    report={};chosen={};index=pd.Index(ids)
    OUT.mkdir(exist_ok=True)
    for tag,fold in folds.items():
        scores=np.full((len(ids),2,4),np.nan)
        for k in range(8):
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                all_queries=index.get_indexer(z['ids'])
                np.testing.assert_array_equal(all_queries[all_queries<n],np.flatnonzero(fold==k))
                assert (all_queries>=0).all()
            for j,label in enumerate(['zero','mixed']):
                eligible=domains[:,j]
                train=np.flatnonzero((fold!=k)&eligible[:n])
                query=all_queries[eligible[all_queries]]
                outcome=y if j else ~y
                path=OUT/f'{tag}_{k}_{label}.npz'
                if not path.exists():
                    values=fit(features,outcome,groups,train,query)
                    np.savez_compressed(path,ids=ids[query],t=train,labels=outcome[train],raw=values)
                with np.load(path) as z:
                    for key,v in [('ids',ids[query]),('t',train),('labels',outcome[train])]:np.testing.assert_array_equal(z[key],v)
                    scores[query]=z['raw']
        assert np.isfinite(scores[domains.any(1)]).all()
        active=same[tag]&((zero&base[tag])|(mixed&~base[tag]))
        prior,random,matched,both=scores.mean(axis=1).T
        choices=dict(matched_expert=matched>0,matched_and_joint=(matched>0)&(both>0),
                     beyond_controls=(prior<=0)&(random<=0)&(matched>0)&(both>0),
                     incremental=(matched>0)&(both>0)&(np.minimum(matched,both)-np.maximum(prior,random)>conf),
                     independent_halves=(scores[:,:,2:]>0).all(axis=(1,2)))
        chosen[tag]={key:v&active for key,v in choices.items()}
    chosen['repeat']={k:v&chosen['ordered'][k]&(base['random']==base['ordered']) for k,v in chosen['random'].items()}
    for tag,choices in chosen.items():
        source='random' if tag=='repeat' else tag
        wrong=y!=base[source][:n]
        regions=dict(all=masks[source]['all'],new_orders=masks[source]['new_orders'],silent=silent,
                     zero_silent=zero[:n]&silent,mixed_silent=mixed[:n]&silent,
                     zero_all=zero[:n]&masks[source]['all'],mixed_all=mixed[:n]&masks[source]['all'])
        rows={}
        for name,flag in choices.items():
            rows[name]={k:count(flag[:n],region,wrong) for k,region in regions.items()}
            rows[name]['test']=int(flag[n:].sum())
            rows[name]['zero_test']=int((flag[n:]&zero[n:]).sum())
            rows[name]['mixed_test']=int((flag[n:]&mixed[n:]).sum())
        report[tag]=rows
        print(tag,[(k,v['all'],v['silent'],v['test']) for k,v in rows.items()],flush=True)
    report['method']=('Fit separate classifiers for non-transport with a complete all-zero bill and transport with positive '
                      'purchases in both service families. For each true exception, contrast it against seven other orders '
                      'with the opposite outcome in a conditional softmax. Compare matched controls against random controls, '
                      'and both against the same classifier without rankings. Calibrate on separate bookings from growth, '
                      'swap the halves and use two whole-booking outer evaluations. Only consider changing the parent in the '
                      'predefined direction for each population. These populations were selected after historical error analysis.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
