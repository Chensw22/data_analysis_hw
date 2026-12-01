"""Replicate balanced donor transfer and test whether keeping transport within spending types helps."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from balanced_passenger_transport_d01 import OUT as PREVIOUS, score_fold, transfer
from age_hazard_evidence_n29 import ART, ROOT, FEES, count
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from replicate_common_manifest_twins_n30 import allocations, policies
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_match_transport_within_receipts'
REPORT = ROOT/'reports/nov23_matched_learning_curve/match_transport_within_receipts_d01.json'
SEEDS = (*TAGS,'50359','66973')


def score(x, views, kind, y, group, train, query):
    results = []
    for learn, labels in GroupKFold(2,shuffle=True,random_state=40301).split(train,groups=group[train]):
        pilot, bank = train[learn],train[labels]
        assert not np.isin(group[query],group[train]).any() and not np.isin(group[pilot],group[bank]).any()
        mdl = boost().fit(x[pilot],y[pilot])
        ix = np.r_[bank,query]
        logits = mdl.predict(x[ix],raw_score=True)
        p = expit(logits)
        metric = [np.clip((v[ix]-v[pilot].mean(0))/np.maximum(v[pilot].std(0),.15),-4,4)
                  / np.sqrt(v.shape[1]) for v in views]
        design = np.column_stack([*metric, logits])
        m = len(bank)
        values = np.c_[y[bank],y[bank]-p[:m]]
        pred = np.full((len(query),2,4),np.nan)
        for j,classes in enumerate((kind>0,kind)):
            for k in np.unique(classes[query]):
                targets = np.flatnonzero(classes[query]==k)
                donors = np.flatnonzero(classes[bank]==k)
                assert len(donors)>48
                a,b,_ = transfer(design[donors],design[m+targets],values[donors])
                pred[targets,j] = np.c_[a[:,0],b[:,0],p[m+targets]+a[:,1],p[m+targets]+b[:,1]]
        assert np.isfinite(pred).all()
        results.append(pred)
    return np.mean(results,axis=0).clip(.001,.999)


def main():
    ids,y,b,known,later,five,hard = load()
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId.to_numpy(str))
    views = matrices(f)
    group = f.PassengerId.str[:4].to_numpy()
    x = np.column_stack(views)
    charges = f[FEES].gt(0).to_numpy()
    kind = charges[:,[1,2]].any(1).astype(int)+2*charges[:,[0,3,4]].any(1)
    n = len(y)
    OUT.mkdir(exist_ok=True)
    proposals = []
    for tag in SEEDS:
        local = np.full((len(ids),2,4),np.nan)
        if tag in TAGS:
            with np.load(PREVIOUS/f'{tag}.npz') as a:
                np.testing.assert_array_equal(a['ids'],ids)
                pooled = a['p']
        else:
            pooled = np.full((len(ids),5),np.nan)
        for tr,q in allocations(tag,ids,y,group):
            local[q] = score(x,views,kind,y,group,tr,q)
            if tag not in TAGS:
                pooled[q],_ = score_fold(x,views,y,group,tr,q)
        signed = (pooled>=.5)!=b[:,None]
        conditioned = (local>=.5)!=b[:,None,None]
        earlier = signed[:,4] & ~signed[:,3] & ~signed[:,0]
        check = signed[:,2] & signed[:,4] & ~signed[:,0]
        voted = conditioned[:,:,3] & conditioned[:,:,1] & ~conditioned[:,:,2] & ~signed[:,0,None]
        new = conditioned[:,:,3] & ~signed[:,4,None] & ~signed[:,0,None]
        rules = dict(previous_limited=earlier, previous_corroborated=check, within_paid=voted[:,0],
                     within_basket=voted[:,1], both=voted.all(1), new_within_both=new.all(1))
        proposals.append(rules)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,pooled=pooled,local=local)
        print(tag,flush=True)
    votes = {k:np.stack([s[k] for s in proposals]) for k in proposals[0]}
    areas = dict(all=np.ones(len(ids),bool),paid_five=five & (kind>0),paid_hard=hard & (kind>0),hard=hard)
    def measure(v,area):
        m=v & area
        return dict(all=count(m[:n],known,y!=b[:n]), earlier=count(m[:n],known & ~later,y!=b[:n]),
                    later=count(m[:n],later,y!=b[:n]),test=int(m[n:].sum()))
    outcome = {k:{p:{a:measure(v,mask) for a,mask in areas.items()} for p,v in policies(s).items()}
               for k,s in votes.items()}
    outcome['method']='Refit both original unrestricted donor matching and receipt-confined matching in five booking allocations. The two added seeds keep all model and transport settings fixed. Compare limiting to paid/unpaid versus the four retail/personal spending patterns. All snapshots reuse the labelled manifest.'
    np.savez_compressed(OUT/'votes.npz',ids=ids,y=y,reference=b,paid=kind>0,**votes)
    REPORT.write_text(json.dumps(outcome,indent=2)+'\n')
    print({k:{p:(r['paid_five']['all'],r['paid_five']['test']) for p,r in bank.items()}
           for k,bank in outcome.items() if k!='method'},flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
