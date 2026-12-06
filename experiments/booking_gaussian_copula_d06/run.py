"""Evaluate fixed copula fits on the two existing booking-disjoint partitions."""
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"

import json
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_shared_shock_d06 import run as old
from experiments.booking_gaussian_copula_d06.likelihood import Sample,check,matrix,nodes
from experiments.xtab_d06.evaluate import metrics,paired
from kaggle_workflow import sha256,validate_submission
import pandas as pd

OUT=ROOT/'artifacts/booking_gaussian_copula_d06'
REPORT=ROOT/'reports/booking_gaussian_copula_d06'
MODES=('real_independent','real_joint','sham_independent','sham_joint')


def fit_fold(tag,ids,y,center,fields,planet,group,whole):
    t,q,pt,pq,parent,source=old.inputs(tag,ids,y,center)
    assert not np.intersect1d(group[t],group[q]).size
    np.testing.assert_array_equal(np.bincount(group[t],minlength=len(whole))[group[t]],whole[group[t]])
    complete=np.bincount(group[q],minlength=len(whole))[group[q]]==whole[group[q]]
    actual=old.model.design(group[q[complete]],pq[complete],fields[q[complete]])
    true=group[t];sham=old.model.shuffle(true,pt,planet[t],5921+(0 if tag=='full' else int(tag[-1])))
    archive=old.OUT/f'{tag}.npz'
    if tag!='full':
        with np.load(archive) as z:
            for k,v in (('ids',ids[q]),('q',q),('t',t),('complete',complete),('labels',y[t]),('ref',parent),('source',source)):
                np.testing.assert_array_equal(z[k],v)
    preds=np.tile(pq,(4,1))
    fits=[];losses=[];max_quad=0.
    for i,grouping in enumerate((true,sham)):
        train=Sample(old.model.design(grouping,pt,fields[t]),y[t])
        for j,joint in enumerate((False,True)):
            beta=train.fit(joint);fits.append(beta)
            preds[2*i+j,complete]=expit(actual.offset+matrix(actual)@beta)
            if tag!='full':
                held=Sample(actual,y[q[complete]])
                group_ll=held.group_losses(beta)
                again=held.group_losses(beta,nodes(64))
                err=float(np.max(np.abs(np.exp(-group_ll[:,1])-np.exp(-again[:,1]))))
                assert err<1e-7,err
                max_quad=max(max_quad,err)
                losses.append(group_ll)
    moved=np.stack([np.where(complete,old.replay(parent,preds[i],preds[i+1],.25,1e-7),parent) for i in (0,2)])
    assert np.isfinite(preds).all() and np.isfinite(moved).all()
    np.testing.assert_array_equal(moved[:,~complete],np.tile(parent[~complete],(2,1)))
    dest=OUT/f'{tag}.npz'
    np.savez_compressed(dest,t=t,q=q,ids=ids[q],source=source,ref=parent,complete=complete,p=preds,params=np.array(fits),
                        transfer=moved,multi_booking_nll=np.array(losses),protocol=sha256(REPORT/'protocol.json'))
    if tag!='full':
        with np.load(dest) as z:
            for i in range(4):
                np.testing.assert_array_equal(z['p'][i,complete],expit(actual.offset+matrix(actual)@z['params'][i]))
    return q,preds,moved,parent,complete,losses,max_quad


def summarize(target,prior,native,transfer):
    output={}
    for i,name in enumerate(('real','sham')):
        independent,joint=native[2*i:2*i+2]
        output[name]=dict(independent=metrics(target,independent),joint=metrics(target,joint),transfer=metrics(target,transfer[i]),
                          native_change=paired(target,joint,independent),transfer_change=paired(target,transfer[i],prior))
    return dict(rows=len(target),parent=metrics(target,prior),**output)


def partition(prefix,common,known,late):
    ids,y,_,_,_,group,whole=common
    outer=np.full(len(y),-1)
    native=np.full((4,len(y)),np.nan);transfer=np.full((2,len(y)),np.nan);prior=np.full(len(y),np.nan)
    complete=np.zeros(len(y),bool);ll=[];quad=[];files={}
    for i in range(5):
        tag=prefix+str(i);tick=perf_counter()
        q,p,m,r,done,loss,check=fit_fold(tag,*common)
        assert (outer[q]==-1).all()
        outer[q]=i;native[:,q]=p;transfer[:,q]=m;prior[q]=r;complete[q]=done
        ll.append(loss);quad.append(check);files[tag]=sha256(OUT/f'{tag}.npz')
        print(tag,round(perf_counter()-tick,2),flush=True)
    np.testing.assert_array_equal(known,outer>=0)
    assert np.isfinite(transfer[:,known]).all()
    scopes={'overall':known,'later':late,'solo':known&(whole[group[:len(y)]]==1),
            'multi_complete':known&complete&(whole[group[:len(y)]]>1),**{f'fold{i}':outer==i for i in range(5)}}
    result={n:summarize(y[m],prior[m],native[:,m],transfer[:,m]) for n,m in scopes.items()}
    group_nll=np.concatenate(ll,axis=1)
    result['whole_booking_nll']=dict(multi_bookings=group_nll.shape[1], fit_by_dependence={
        name:dict(independent_draws=float(group_nll[i,:,0].mean()),copula_draws=float(group_nll[i,:,1].mean()))
        for i,name in enumerate(MODES)},held_max_pattern_probability_difference_32_vs_64=max(quad))
    result['incomplete_passengers']=int(np.count_nonzero(known&~complete))
    result['fold_packet_hashes']=files
    return result


def main():
    numerical=check()
    ids,y,members,known,late=old.load_members()
    fields,planet=old.fields(ids)
    _,group,whole=np.unique(ids.astype('U4'),return_inverse=True,return_counts=True)
    common=(ids,y,members.mean(0),fields,planet,group,whole)
    report=dict(numerics=numerical,protocol_sha256=sha256(REPORT/'protocol.json'))
    hist=partition('fold',common,known,late);alt=partition('alt',common,np.ones_like(known),late)
    def positive(res):
        s=res['overall']
        return s['real']['transfer_change']['net']>max(0,s['sham']['transfer_change']['net'])
    gn=hist['whole_booking_nll']['fit_by_dependence']['real_joint']
    eligible=bool(positive(hist) and positive(alt) and hist['later']['real']['transfer_change']['net']>=0
                  and gn['copula_draws']<gn['independent_draws'])
    report.update(historical=hist,alternate=alt,eligible=eligible)
    if eligible:
        q,p,m,ref,done,_,_=fit_fold('full',*common)
        np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
        dest=OUT/'candidate.csv'
        pd.DataFrame(dict(PassengerId=ids[q],Transported=m[0]>=.5)).to_csv(dest,index=False)
        report['local_export']=validate_submission(dest,ROOT/'data/official/test.csv')
    (REPORT/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('eligible',eligible)
    for name,r in (('historical',hist),('alternate',alt)):
        print(name,r['overall']['real']['transfer_change'],r['overall']['sham']['transfer_change'],r['whole_booking_nll'])


if __name__=='__main__':
    with threadpool_limits(1):main()
