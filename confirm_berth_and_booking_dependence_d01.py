"""Retain feasible berth triples and booking size/position pairs in a matched joint-likelihood control."""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from five_scored_releases_d01 import load
from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
from nested_consensus_error_students_n30 import boost
from reconstruct_joint_manifest_marks_d01 import OUT as PRIOR, prepare_mark, view

OUT = ART/'dec01_confirm_berth_and_booking_dependence'
REPORT = ROOT/'reports/nov23_matched_learning_curve/confirm_berth_and_booking_dependence_d01.json'
TAGS = ('d01-jmark-77317','d01-jmark-62927','contiguous','d01-verify-57119','d01-verify-82153')


def kernels(marks):
    codes,patterns,widths,transitions,_,_ = marks
    blocks = []
    for cols in ([0,1,2],[3,4]):
        events,keys = np.unique(patterns[:,cols],axis=0,return_inverse=True)
        roll = np.ones((len(events),len(events)))
        for j,col in enumerate(cols):
            roll *= transitions[col][events[:,j,None],events[:,j]]
        # A berth or a booking mark may only take a historically observed raw-field combination.
        roll /= roll.sum(1,keepdims=True)
        np.testing.assert_allclose(roll.sum(1),1.)
        blocks.append(roll[keys[:,None],keys])
    marginal = [k[patterns[:,j,None],patterns[:,j]] for j,k in enumerate(transitions)]
    return np.stack([blocks[0]*blocks[1],*blocks,*marginal])


def get_probs(context, mark, y, grow, bank, query, seed, prob_kernel):
    codes,patterns,widths,transitions,_,split = mark
    forest = ExtraTreesRegressor(n_estimators=12,max_features=.8,max_depth=7,min_samples_leaf=40,
                                  n_jobs=1,random_state=seed).fit(context[grow],split[grow])
    leaves = forest.apply(context[np.r_[bank,query]])
    result = np.zeros((len(query),2,3))
    for c in (0,1):
        cc = bank[y[bank]==c]
        weights = np.bincount(codes[cc],minlength=len(patterns))/len(cc)
        prior = np.einsum('i,kij->kj',weights,prob_kernel)
        for leaf in leaves.T:
            seen,hold = leaf[:len(bank)],leaf[len(bank):]
            for node in np.unique(hold):
                rows = bank[(seen==node)&(y[bank]==c)]
                chosen = np.flatnonzero(hold==node)
                unique,frequencies = np.unique(codes[rows],return_counts=True)
                local,idmap = np.unique(codes[query[chosen]],return_inverse=True)
                hist = np.einsum('i,kij->kj',frequencies,prob_kernel[:,unique][:,:,local])
                smoothed = (hist+8*prior[:,local])/(len(rows)+8)
                # Joint mark, two independently generated complete blocks, then all individual fields.
                table = np.stack([smoothed[0],smoothed[1:3].prod(0),smoothed[3:].prod(0)],axis=1)
                result[chosen,c] += table[idmap]
    return result/leaves.shape[1]


def run():
    ids,y,b,known,later,_,_ = load()
    n=len(y)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/file) for file in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId,ids)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        region=a['new']
    x,views=view(f)
    context,place=views['location']
    mark=prepare_mark(place)
    kernel=kernels(mark)
    fees=f[FEES].gt(0).to_numpy()
    g=f.PassengerId.str[:4].to_numpy()
    areas=dict(all=np.ones(len(ids),bool),remaining=region,zero=region&~fees.any(1)&b,
               mixed=region&fees[:,[0,3,4]].any(1)&fees[:,[1,2]].any(1)&~b)
    def summary(flag):
        return {s:dict(**count(flag[:n],known&m[:n],b[:n]!=y),later=count(flag[:n],later&m[:n],b[:n]!=y),
                      test=int((flag[n:]&m[n:]).sum())) for s,m in areas.items()}
    OUT.mkdir(exist_ok=True)
    plans=[];records={}
    for step,tag in enumerate(TAGS):
        order,ranks=np.unique(g,return_inverse=True)
        fold=np.minimum(4,5*ranks//len(order)) if tag=='contiguous' else allocation(g,tag,5)
        half=allocation(g,tag+'bank',2)
        score=np.full((len(ids),7),np.nan);ll=np.zeros((n,3))
        for k in range(5):
            t=np.flatnonzero(fold[:n]!=k);q=np.flatnonzero(fold==k)
            assert not np.isin(g[t],g[q]).any()
            direct=boost().fit(x[t],y[t]).predict(x[q],raw_score=True)
            prior=boost().fit(context[t],y[t]).predict(context[q],raw_score=True)
            p=0
            for h in (0,1):
                grow=t[half[t]==h];bank=t[half[t]!=h]
                assert not np.isin(g[grow],g[bank]).any()
                p+=get_probs(context,mark,y,grow,bank,q,13211+31*step+2*k+h,kernel)
            unpooled=np.log(p/2)
            seen=np.flatnonzero(q<n)
            ll[q[seen]]=unpooled[seen,y[q[seen]].astype(int)]
            rat=unpooled[:,1]-unpooled[:,0]
            score[q]=np.c_[direct,prior,prior[:,None]+rat,direct+rat[:,0]-rat[:,1],direct+rat[:,0]-rat[:,2]]
        assert np.isfinite(score).all()
        direct,prior,joint,block,element,jb,je=((score>=0)!=b[:,None]).T
        rules=dict(all_field_control=joint&~element&je&~direct, block_control=joint&~block&jb&~direct,
                   both_controls=joint&~element&~block&jb&je&~direct,block_direct=jb&~direct)
        plans.append(rules)
        records[tag]=dict(mean_log_likelihood=ll.mean(0).tolist(),action={key:summary(m) for key,m in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,score=score,fold=fold)
        print(tag,records[tag]['action']['block_control']['zero'],flush=True)
    def aggregate(votes,required):
        return {name:np.stack([row[name] for row in votes]).sum(0)>=required for name in votes[0]}
    original=aggregate(plans[:3],2);new=aggregate(plans[3:],2);five=aggregate(plans,3)
    repeated={name:original[name]&new[name] for name in original}
    with np.load(PRIOR/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        previous=a['location_corroborated']
    export=dict(**five,confirmed_block=previous&new['block_control'],
                full_replication=previous&repeated['both_controls'])
    for label,m in export.copy().items():
        export[label+'_zero']=m&areas['zero']
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,b=b,remaining=region,**export)
    report=dict(partitions=records,original_majority={k:summary(v) for k,v in original.items()},
                new_both={k:summary(v) for k,v in new.items()},all_majority={k:summary(v) for k,v in five.items()},
                both_stages={k:summary(v) for k,v in repeated.items()},combined={k:summary(v) for k,v in export.items()},
                columns=['joint','independent berth and booking blocks','independent individual fields'],
                method='Restrict the two generating blocks to observed berth triples and booking-size/slot pairs. '
                'The shared conditional leaf marginals and smoothing are identical for joint versus independent blocks. '
                'Two additional whole-order random splits follow the initial two random and contiguous tests. '
                'The targeted zero-receipt cohort was selected after the initial measurements.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print('confirmed',report['combined']['confirmed_block_zero'],report['combined']['full_replication_zero'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
