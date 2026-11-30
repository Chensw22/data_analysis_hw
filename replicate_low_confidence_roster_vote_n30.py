"""Refit the three unchanged low-confidence voter families on two more whole-booking assignments."""
import json

import numpy as np
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from average_manifest_dependence_trees_n30 import fields, fit as tree_likelihood
from broad_repair_frontier_n30 import OUT as FRONTIER
from count_broad_agreement_repairs_n30 import OUT as BROAD
from four_tied_releases_n30 import data
from paired_view_interactions_n28 import matrices
from parity_receipt_conditioning_n30 import fit as joint_receipt, receipt
from replicate_pairwise_reversals_n30 import OUT as PAIRS
from route_consensus_age_receipt_n30 import membership

SEEDS=(31817,35729)
FAMILIES=('joint_receipt','all_trees','learned_pairs')
OUT=ART/'nov30_replicate_low_confidence_roster_vote'
REPORT=ROOT/'reports/nov23_matched_learning_curve/replicate_low_confidence_roster_vote_n30.json'


def run():
    frame,y,_,ids,_,conf,base,masks,_,_=data()
    parent=base['random'];n=len(y)
    with np.load(FRONTIER/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        scope=z['scope']&(conf<np.log(1.5))
        original=z['scope']&z['low_confidence_vote']
    with np.load(BROAD/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        before=np.stack([scope&z[k] for k in FAMILIES])
    np.testing.assert_array_equal(original,before.any(0))
    assert scope[:n].sum()==192 and scope[n:].sum()==115
    g=np.array([s[:4] for s in ids]); reg,_,berth,party=matrices(frame)
    order=np.unique(g[:n])
    lower=np.searchsorted(order,g[:n])<len(order)//2
    context=np.c_[reg,berth,party];amt=frame[FEES].to_numpy()
    state=receipt(amt);missing=(np.isnan(amt)*(1<<np.arange(5))).sum(1)
    x=fields(frame);sizes=x.max(0)+1
    reference_direction=np.where(parent,-1,1)
    out=[]
    OUT.mkdir(exist_ok=True)
    for seed in SEEDS:
        fold=np.empty(n,int)
        for k,(_,q) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g[:n],groups=g[:n])): fold[q]=k
        both=np.r_[fold,membership(g[n:],str(seed),g[:n],fold)]
        scores=np.full((len(ids),3),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k);qa=np.flatnonzero(both==k);q=qa[scope[qa]]
            path=OUT/f'{seed}_{k}.npz'
            if not path.exists():
                assert not np.isin(g[t],g[q]).any()
                joint=joint_receipt(context,amt,state,missing,y,t,q)[:,3]-.5
                tree=tree_likelihood(x,sizes,y,t,q)[:,2]
                with np.load(PAIRS/f'{seed}_{k}.npz') as p:
                    for key,expected in [('ids',ids[qa]),('t',t),('labels',y[t])]:
                        np.testing.assert_array_equal(p[key],expected)
                    pair=p['scores'][scope[qa],2]
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],pred=np.column_stack([joint,tree,pair]))
            with np.load(path) as p:
                for key,expected in [('ids',ids[q]),('t',t),('labels',y[t])]:
                    np.testing.assert_array_equal(p[key],expected)
                scores[q]=p['pred']
        assert np.array_equal(np.isfinite(scores).all(1),scope)
        votes=(scores*reference_direction[:,None]>0).T
        out.append(votes)
    bank=np.stack(out)
    def stats(flag):
        known=masks['random']['all'];later=masks['random']['new_orders'];wrong=y!=parent[:n]
        return {**{name:count(flag[:n],area,wrong) for name,area in
                   [('all',known),('earlier',known&~later),('later',later),('lower_orders',known&lower),('higher_orders',known&~lower)]},
                'test':int(flag[n:].sum()),'test_ids':ids[n:][flag[n:]].tolist()}
    family_results={}
    for i,name in enumerate(FAMILIES):
        individual=bank[:,i,:]
        family_results[name]={'original':stats(before[i]),**{str(s):stats(v) for s,v in zip(SEEDS,individual)},
                              'all_confirm':stats(before[i]&individual.all(0))}
    flags=bank.any(1)
    plans={'original':original,**{str(s):v for s,v in zip(SEEDS,flags)},'new_both':flags.all(0),
           'all_confirm':original&flags.all(0),'same_family_confirm':(before&bank.all(0)).any(0)}
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,scope=scope,before=before,votes=bank,**plans)
    report=dict(families=family_results,results={name:stats(v) for name,v in plans.items()},
                method='Keep the original population, confidence cutoff, three model families and any-family vote fixed. '
                'The original used a majority across three allocations within each family. Now refit all three on two other whole-order assignments. '
                'Pair-model scores are aligned to their matching fitted train indices in existing original score files. '
                'Joint receipt and every-tree scores are genuinely refit on the complete corresponding training folds. '
                'Only the 192 eligible training and 115 eligible test queries need predicting; training still uses all eligible fold observations. '
                'New random allocations reuse the local passenger labels and do not produce a new outcome holdout.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['results'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
