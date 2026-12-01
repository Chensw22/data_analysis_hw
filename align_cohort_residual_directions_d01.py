"""Test cohort links based on residual direction reproduced across independent order banks."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load
from share_residual_slopes_between_passenger_cohorts_d01 import TAGS, cohort_fields, regularizer, residual_fit

OUT=ART/'dec01_align_cohort_residual_directions'
REPORT=ROOT/'reports/nov23_matched_learning_curve/align_cohort_residual_directions_d01.json'
MODES=('independent','similar_fields','similar_errors','shuffled_error_links')


def error_links(z,cohort,y,p,banks,calibration,normal,seed):
    m=cohort.max()+1
    directional=[]
    for k in range(2):
        use=calibration[banks[calibration]==k]
        errors=y[use]-p[use]
        profile=np.zeros((m,z.shape[1]))
        sample=np.bincount(cohort[use],minlength=m)
        np.add.at(profile,cohort[use],z[use]*errors[:,None])
        centered=profile-sample[:,None]*np.mean(z[use]*errors[:,None],axis=0)
        directional.append(centered/np.sqrt(sample[:,None]+24))
    u,v=directional
    similarities=(u@v.T+v@u.T)/2
    # Use only reproducible positive associations, excluding each cohort itself.
    np.fill_diagonal(similarities,0.)
    candidates=np.argsort(-similarities,axis=1,kind='stable')[:,:3]
    adj=np.zeros_like(similarities)
    np.put_along_axis(adj,candidates,np.maximum(0.,np.take_along_axis(similarities,candidates,axis=1)),axis=1)
    adj=(adj+adj.T)/2
    laplacian=np.diag(adj.sum(1))-adj
    laplacian*=np.trace(normal)/max(np.trace(laplacian),1.e-9)
    off=np.sum(adj>0)//2
    supported=(u*v).sum(1)>0
    order=np.random.default_rng(seed).permutation(m)
    np.testing.assert_allclose(laplacian.sum(1),0.,atol=1.e-10)
    return laplacian,laplacian[np.ix_(order,order)],dict(links=int(off),positive_self_replicates=int(supported.sum()))


def run():
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    domain,raw=cohort_fields(frame)
    features=np.column_stack(matrices(frame))
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    wrong=parent[:n]!=y
    scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],late=later)
    def stats(mask):
        return {name:count(mask[:n],m,wrong) for name,m in scopes.items()} | {'test':int(mask[n:].sum())}
    OUT.mkdir(exist_ok=True)
    result={}
    rules=[]
    for tag in TAGS:
        fold=group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        rotation=allocation(group,tag+'split',2)
        bank=allocation(group,tag+'independent-residual',2)
        scores=np.full((len(ids),len(MODES)),np.nan)
        diagnostics=[]
        for k in range(4):
            t=np.flatnonzero(early&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            assert not np.isin(group[t],group[q]).any()
            normalized=((raw-raw[t].mean(0))/raw[t].std(0).clip(.15)).clip(-5,5)
            normal,_=regularizer(domain,normalized,t,91001+k)
            ridge=24*np.eye(domain.max()+1)
            outputs=[]
            for j in range(2):
                learn=t[rotation[t]!=j]
                calibrate=t[rotation[t]==j]
                ask=np.r_[calibrate,q]
                assert not np.isin(group[learn],group[ask]).any()
                p=np.zeros(len(ids))
                p[ask]=boost().fit(features[learn],y[learn]).predict_proba(features[ask])[:,1]
                z=np.c_[np.ones(len(ids)),normalized]
                real,sham,info=error_links(z,domain,y,p,bank,calibrate,normal,88243+k)
                diagnostics.append(info)
                raw_offset=logit(p.clip(.001,.999))
                design=np.c_[normalized,raw_offset/4]
                outputs.append(np.column_stack([residual_fit(design,domain,y,raw_offset,calibrate,q,ridge+38*v)
                                                for v in (np.zeros_like(real),normal,real,sham)]))
            scores[q]=np.mean(outputs,axis=0)
        assert np.isfinite(scores).all()
        independent,similar,learned,shuffle=((scores>=0)!=parent[:,None]).T
        proposals=dict(learned=learned, incremental=learned&~independent&~similar,
                       error_graph_only=learned&~independent&~similar&~shuffle)
        rules.append(proposals)
        result[tag]=dict(links=diagnostics,actions={key:stats(mask) for key,mask in proposals.items()},
                         correct=dict(zip(MODES,((scores[:n][known]>=0)==y[known,None]).sum(0).tolist(),strict=True)))
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,**proposals)
    result['repeated']={key:stats(np.stack([r[key] for r in rules]).sum(0)>=2) for key in rules[0]}
    REPORT.write_text(json.dumps(dict(reference=59199611,modes=MODES,results=result,method=
        'Compare cross-products of centered outcome residual directions across two disjoint calibration-order '
        'banks. Use the resulting positive relationships to share slopes, controlling graph strength and '
        'nodes, with a rotated graph as a negative control. Independent and similar-profile arms are '
        'matched to the preceding experiment. The relation fitting and outcome calibration both exclude '
        'every outer query and every reserved late booking.'),indent=2)+'\n')
    print(result['repeated'])
    for tag in TAGS:print(tag,result[tag]['correct'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
