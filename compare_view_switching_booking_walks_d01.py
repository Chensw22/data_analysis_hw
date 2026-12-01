"""Measure whether switching between manifest views improves cross-booking residual transfer."""
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.special import expit, logit
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

OUT = ART/'dec01_compare_view_switching_booking_walks'
REPORT = ROOT/'reports/nov23_matched_learning_curve/compare_view_switching_booking_walks_d01.json'
TAGS = ('view-walk-62921','view-walk-30137','contiguous')
PATHS = ('direct','repeat_view','switch_view','rotated_second_leg')
MODELS = ('plain','direct','repeat_view','switch_view','rotated_second_leg')


def graph(view, groups):
    """Use up to 12 distinct orders for every passenger and no own-booking edge."""
    z=((view-np.median(view,axis=0))/view.std(0).clip(.15)).clip(-5,5) / np.sqrt(view.shape[1])
    distance,indices=NearestNeighbors(n_neighbors=80,n_jobs=1).fit(z).kneighbors(z)
    weights=[];sources=[];targets=[]
    for index,(dist,neighbours) in enumerate(zip(distance,indices,strict=True)):
        candidates=np.flatnonzero(groups[neighbours]!=groups[index])
        _,where=np.unique(groups[neighbours[candidates]],return_index=True)
        positions=candidates[np.sort(where)[:12]]
        d=dist[positions]
        weights.extend(np.exp(-d**2/max(d[-1]**2,.04)))
        sources.extend(np.repeat(index,len(positions)))
        targets.extend(neighbours[positions])
    matrix=csr_matrix((weights,(sources,targets)),shape=(len(groups),len(groups)))
    r,c=matrix.nonzero()
    assert (groups[r]!=groups[c]).all()
    degree=np.asarray(matrix.sum(1)).ravel()
    assert (degree>0).all()
    return diags(1/degree)@matrix


def pooled_graph(view, groups, matrix):
    """Include all distinct orders when more rows tie than the entire search cap."""
    _, profile, size = np.unique(view, axis=0, return_inverse=True, return_counts=True)
    _, profile_order, members = np.unique(np.c_[profile, groups], axis=0, return_inverse=True, return_counts=True)
    large = size[profile] > 80
    rows = np.arange(len(groups))
    booking_weight = 1 / members[profile_order]
    profile_sum = csr_matrix((booking_weight, (profile, rows)), shape=(len(size), len(rows)))
    order_sum = csr_matrix((booking_weight, (profile_order, rows)), shape=(len(members), len(rows)))
    available = np.asarray(profile_sum.sum(1)).ravel()[profile[large]] - 1
    assert (available > 0).all()
    def propagate(values):
        out = matrix @ values
        pooled = (profile_sum @ values)[profile[large]]
        same_booking = (order_sum @ values)[profile_order[large]]
        out[large] = (pooled - same_booking) / available[:,None]
        return out
    np.testing.assert_allclose(propagate(np.ones((len(groups),1))),1.)
    return propagate, int(large.sum())


def maps(graphs, anchors, permutation):
    """Two-step controls share the first graph and donor quantities."""
    one=[propagate(anchors) for propagate in graphs]
    direct=sum(one)/len(graphs)
    repeated=sum(propagate(signal) for propagate,signal in zip(graphs,one,strict=True))/len(graphs)
    switched=(graphs[0](one[1])+graphs[1](one[0]))/2
    rotated=(graphs[0](one[1][permutation])+graphs[1](one[0][permutation]))/2
    fields=np.stack([direct,repeated,switched,rotated],axis=1)
    # Each bank includes residual, estimated logistic variance and available mass.
    residual,variance,mass=fields.reshape(len(anchors),len(PATHS),3,3).transpose(3,0,1,2)
    nudges=residual/(.075+variance)
    return np.concatenate([nudges.mean(2,keepdims=True),
                           np.min(nudges,axis=2,keepdims=True),
                           np.max(nudges,axis=2,keepdims=True), mass.sum(2,keepdims=True)],axis=2)


def run(pool_identical=False):
    ids,y,base,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    groups=frame.PassengerId.str[:4].astype(int).to_numpy()
    views=matrices(frame)
    a,fees,berth,party=views
    matrices_by_view=[graph(x,groups) for x in (np.column_stack([a,berth,party]),fees)]
    graphs=[matrix.dot for matrix in matrices_by_view]
    pooled = 0
    if pool_identical:
        graphs[1],pooled=pooled_graph(fees,groups,matrices_by_view[1])
    output = OUT.with_name('dec01_pool_identical_booking_walks') if pool_identical else OUT
    report = REPORT.with_name('pool_identical_booking_walks_d01.json') if pool_identical else REPORT
    no_pay=~frame[FEES].gt(0).any(axis=1).to_numpy()
    plan_order=np.argsort(groups,kind='stable')
    # Offset the second leg with a whole-manifest rotation. This placebo
    # retains the same collection of residual fields and no new outcome labels.
    shifted=np.empty(len(ids),int)
    shifted[plan_order]=np.roll(plan_order,len(ids)//3)
    eligible=~np.isin(groups[:n],np.unique(groups[:n][later]))
    early=np.r_[known&eligible,np.zeros(len(ids)-n,bool)]
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        confidence=archive['conf']
    x=np.column_stack(views)
    wrong=base[:n]!=y
    direction=np.where(base,-1.,1.)
    def stats(flag):
        scopes=dict(all=known,common=known&common[:n],persistent=known&quiet[:n],
                    late=later,zero=known&no_pay[:n])
        return {key:count(flag[:n],m,wrong) for key,m in scopes.items()}|{'test':int(flag[n:].sum())}
    output.mkdir(exist_ok=True)
    results={}
    masks=[]
    for tag in TAGS:
        fold=groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        bank=allocation(groups,tag+'source',3)
        readout=allocation(groups,tag+'readout',4)
        scores=np.full((len(ids),len(MODELS)),np.nan)
        raw_votes=np.full((len(ids),len(PATHS)),np.nan)
        geometry_summaries=[]
        for k in range(4):
            t=np.flatnonzero(eligible&(fold[:n]!=k))
            q=np.flatnonzero(fold==k)
            assert not np.isin(groups[t],groups[q]).any()
            anchors=np.zeros((len(ids),9))
            for j in range(3):
                donor=t[bank[t]==j]
                fit=t[bank[t]!=j]
                assert not np.isin(groups[fit],groups[donor]).any()
                p=boost().fit(x[fit],y[fit]).predict_proba(x[donor])[:,1]
                anchors[donor,3*j:3*j+3]=np.c_[y[donor]-p,p*(1-p),np.ones(len(donor))]
            assert not anchors[q].any()
            terms=maps(graphs,anchors,shifted)
            geo=terms.copy()
            geo[:,:,:3]*=direction[:,None,None]
            direct=boost().fit(x[t],y[t]).predict_proba(x[q])[:,1]
            probability=np.zeros(len(ids))
            probability[q]=logit(direct.clip(.002,.998))
            base_features=np.c_[base,no_pay,confidence,probability*direction]
            readouts=[base_features,*[np.c_[base_features,geo[:,j]] for j in range(len(PATHS))]]
            for j in range(4):
                learn=np.flatnonzero(early&(fold==k)&(readout!=j))
                query=q[readout[q]==j]
                assert not np.isin(groups[learn],groups[query]).any()
                for index,design in enumerate(readouts):
                    scores[query,index]=fit_offset(design,-confidence,wrong,learn,query)
            raw_votes[q]=(probability[q,None]+terms[q,:,0])
            geometry_summaries.append(dict(source_orders=int(len(np.unique(groups[t]))),
                average_source_mass=np.mean(terms[q,:,3],axis=0).tolist()))
        assert np.isfinite(scores).all() and np.isfinite(raw_votes).all()
        vanilla,one,same,changed,placebo=(scores>0).T
        norm=raw_votes>=0
        rules=dict(switch_raw=norm[:,2]!=base, switch_only_readout=changed&~vanilla&~one&~same,
                   specific_switch=changed&~vanilla&~one&~same&~placebo,
                   corroborated=changed&(norm[:,2]!=base))
        masks.append(rules)
        results[tag]=dict(coverage=geometry_summaries,actions={key:stats(v) for key,v in rules.items()},
                          brier=np.square(expit(scores[:n][known])-wrong[known,None]).mean(0).tolist())
        np.savez_compressed(output/f'{tag}.npz',ids=ids,y=y,scores=scores,path_logits=raw_votes,fold=fold,**rules)
        print(tag,results[tag]['actions']['specific_switch'],flush=True)
    rule_set={key:np.stack([m[key] for m in masks]).sum(0)>=2 for key in masks[0]}
    results['repeated']={key:stats(mask) for key,mask in rule_set.items()}
    np.savez_compressed(output/'actions.npz',ids=ids,y=y,parent=base,**rule_set)
    report.write_text(json.dumps(dict(reference=59199611,models=MODELS,results=results,
        pooled_identical_charge_rows=pooled,method=
        'Create separate nearest-booking graphs for charges and for registration, cabins and companions. '
        'Compare one step, two steps in the same view, or two steps switching view. Every edge uses a '
        'different booking. Three disjoint source banks receive residuals from independent fits and all '
        'query and reserved late bookings are unlabeled for propagation. A rotated second leg preserves '
        'source fields but breaks the geographic link. The readout sees only other early orders within the '
        'same out-of-fold graph. The historical public incumbent was previously selected on local labels. '
        'The pooling arm gives one vote to every other booking for charge profiles with over 80 exact matches.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool-identical',action='store_true')
    args=parser.parse_args()
    with threadpool_limits(1):
        run(args.pool_identical)
