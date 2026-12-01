"""Inventory independent kinds of objections across the full local and test release populations."""
import json

import numpy as np
import pandas as pd
from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_local_manifest_contexts_d01 import TAGS as CONTEXT_TAGS
from factor_companion_agreement_d01 import OUT as COMPANION
from factor_zero_receipt_likelihood_d01 import OUT as ZERO
from independent_training_support_for_solos_d01 import OUT as SOLO
from infer_outcomes_from_passenger_triples_d01 import OUT as TRIPLES
from integrate_receipt_perturbations_tabicl_d01 import OUT as CONTEXT
from inventory_support_model_disagreements_d01 import OUT as PRIOR
from learn_receipt_distance_from_outcomes_d01 import OUT as METRIC, TAGS
from regularize_local_receipt_sensitivity_d01 import OUT as NETWORK
from six_scored_releases_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

OUT=ART/'dec01_map_new_models_across_all_shared_misses'
REPORT=ROOT/'reports/nov23_matched_learning_curve/map_new_models_across_all_shared_misses_d01.json'


def run():
    ids,y,b,known,later,six,_=load()
    n=len(y)
    df=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,df.PassengerId)
    group=df.PassengerId.str[:4].to_numpy()
    size=df.PassengerId.str[:4].map(df.PassengerId.str[:4].value_counts()).to_numpy()
    no_pay=~df[FEES].gt(0).any(axis=1).to_numpy()
    all_rows=np.ones(len(ids),bool)
    with np.load(PRIOR/'aligned.npz') as d:
        np.testing.assert_array_equal(ids,d['ids'])
        previous=six&~d['votes'].any(1)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as d:
        np.testing.assert_array_equal(ids,d['ids'])
        conf=d['conf']
    wrong=y!=b[:n]
    def repeated(folder,tags,margin,scope):
        bank=[]
        for tag in tags:
            with np.load(folder/f'{tag}.npz') as a:
                np.testing.assert_array_equal(ids,a['ids'])
                np.testing.assert_array_equal(y,a['y'])
                s=margin(a['scores'])
                assert np.isfinite(s[scope]).all()
                bank.append((s>0)!=b)
        return scope & (np.stack(bank).sum(0)>=2)
    solo=size==1
    with np.load(SOLO/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        solo_risk=(a['p'][:,1,:]>.5)!=b[:,None]
    methods=dict(kernel=(all_rows,repeated(METRIC,TAGS,lambda s:s[:,2],all_rows)),
        neural=(all_rows,repeated(NETWORK,TAGS,lambda s:s[:,2]-.5,all_rows)),
        tabicl=(all_rows,repeated(CONTEXT,CONTEXT_TAGS,lambda s:s.mean(1)-.5,all_rows)),
        solo_banks=(solo,solo&(solo_risk.sum(1)>=3)),
        pair=(size>1,repeated(COMPANION,('peer-51083','peer-74093','contiguous'),lambda s:s[:,1]-.5,size>1)),
        triple=(size>2,repeated(TRIPLES,('trio-74279','trio-61927','contiguous'),lambda s:s[:,1]-.5,size>2)),
        no_spend=(no_pay,repeated(ZERO,('absence-61979','absence-42131','contiguous'),
                                 lambda s:s[:,2:].mean(1),no_pay)))
    names=list(methods)
    active=np.column_stack([m[0] for m in methods.values()])
    votes=np.column_stack([m[1] for m in methods.values()])
    total=active.sum(1)
    degree=votes.sum(1)
    def stats(v):
        regions=dict(all=all_rows,shared=six,old_unresolved=previous,solo_shared=six&solo,
                     multi_shared=six&~solo,zero_shared=six&no_pay,paid_shared=six&~no_pay)
        return {key:dict(**count(v[:n],known&m[:n],wrong),late=count(v[:n],later&m[:n],wrong),
            test=int((v[n:]&m[n:]).sum())) for key,m in regions.items()}
    # Cross-fit calibration of the disagreement fraction versus source identity.
    # Base scores are archival OOF outputs from different protocols. This second stage
    # separates its own groups but does not constitute a nested refit of the archive.
    early=np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    counts=np.c_[b,conf,degree/total,size==1,no_pay]
    individual=np.column_stack([counts,votes,votes*np.where(b,-1,1)[:,None]])
    scores=[]
    for tag in ('joint-vote-readout-57943','joint-vote-readout-13681','contiguous'):
        folds=group.astype(int)*4//(group.astype(int).max()+1) if tag=='contiguous' else allocation(group,tag,4)
        pred=np.zeros((len(ids),2))
        for k in range(4):
            t=np.flatnonzero(early&six&(folds!=k))
            q=np.flatnonzero(six&(folds==k))
            assert not np.isin(group[t],group[q]).any()
            for j,features in enumerate((counts,individual)):
                pred[q,j]=fit_offset(features,-conf,wrong,t,q)
        scores.append(six[:,None]&(degree>0)[:,None]&(pred>0))
    routed=np.stack(scores).sum(0)>=2
    rules=dict(any_objection=degree>0,two_or_more=degree>=2,strict_majority=2*degree>total,
               unanimous=degree==total,no_objection=degree==0,calibrated_count=routed[:,0],
               calibrated_sources=routed[:,1],both_calibrations=routed.all(1))
    report=dict(reference=59194640,population=stats(all_rows),individual={k:stats(v[1]) for k,v in methods.items()},
        policies={k:stats(v) for k,v in rules.items()},method=
        'Use complete forecasts from seven methods, accounting for applicability. Six use a majority of '
        'three whole-booking replays; solo trees use three of five overlapping large training complements. '
        'Methods share underlying passenger data. A calibrated risk model compares a vote fraction with '
        'named sources and direction; three disjoint-order readout replays exclude all reserved late orders. '
        'The union is descriptive. In the no-objection inventory, fixed/harmed mean baseline errors/correct.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=b,active=active,votes=votes,names=names,
                        previous=previous,routed=routed,unchallenged=six&(degree==0))
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    for k in rules:
        print(k,report['policies'][k]['shared'],report['policies'][k]['old_unresolved'])


if __name__=='__main__':
    run()
