"""Compare normalized class-conditional manifest likelihoods with shallow and deep categorical histories."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from average_manifest_dependence_trees_n30 import fields
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from learn_model_disputes_n30 import inputs
from tabicl_pair_evidence_n30 import TAGS

OUT=ART/'nov30_higher_order_manifest_likelihood'
REPORT=ROOT/'reports/nov23_matched_learning_curve/higher_order_manifest_likelihood_n30.json'


def contexts(x, sequence):
    result=[];size=x.max(0)+1
    for j,k in enumerate(sequence):
        current=np.zeros(len(x),np.int32);depths=[]
        for parent in sequence[max(0,j-4):j][::-1]:
            # Compress equivalence classes of observed field values without using outcomes.
            current=np.unique(current.astype(np.int64)*size[parent]+x[:,parent],return_inverse=True)[1].astype(np.int32)
            depths.append((current,int(current.max()+1)))
        result.append((int(k),int(size[k]),depths))
    return result


def fit_chain(x,chain,y,t,q):
    likelihood=np.zeros((len(q),2,3))
    for label in (0,1):
        train=t[y[t]==label]
        for k,size,depths in chain:
            marginal=(np.bincount(x[train,k],minlength=size)+.5)/(len(train)+.5*size)
            probability=marginal[x[q,k]]
            likelihood[:,label,0]+=np.log(probability)
            shallow=probability
            for j,(code,level_count) in enumerate(depths):
                ct=np.bincount(code[train]*size+x[train,k],minlength=level_count*size).reshape(-1,size)
                selected=ct[code[q],x[q,k]];n=ct.sum(1)[code[q]]
                # Each history backs off to its shorter suffix. For any fixed
                # context the resulting predictive probabilities sum to one.
                probability=(selected+12*probability)/(n+12)
                if j==0:shallow=probability
            likelihood[:,label,1]+=np.log(shallow)
            likelihood[:,label,2]+=np.log(probability)
    return likelihood


def run():
    ids,y,b,elig,conf,masks,hard,g,_=inputs();n=len(y);idx=pd.Index(ids)
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId.to_numpy(str));x=fields(f).astype(np.int32)
    rng=np.random.default_rng(301117)
    sequences=[np.arange(x.shape[1]),np.arange(x.shape[1])[::-1]]
    for _ in range(5):
        order=rng.permutation(x.shape[1]);sequences.extend([order,order[::-1]])
    all_chains=[contexts(x,seq) for seq in sequences]
    OUT.mkdir(exist_ok=True);votes={};accuracy={}
    for tag in TAGS:
        scores=np.full((len(ids),5),np.nan)
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids']);np.testing.assert_array_equal(z['labels'],y[t])
                assert (q>=0).all() and np.isnan(scores[q]).all() and not np.isin(g[q],g[t]).any()
            density=np.stack([fit_chain(x,chain,y,t,q) for chain in all_chains])
            prior=np.log(np.bincount(y[t].astype(int),minlength=2)/len(t))
            weighted=density+prior[None,None,:,None]
            mix=logsumexp(weighted,axis=0)
            odds=mix[:,1]-mix[:,0]
            by_order=weighted[:,:,1,2]-weighted[:,:,0,2]
            scores[q]=np.column_stack([odds,by_order[:, :].mean(0),np.median(by_order,axis=0)])
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores)
        independent,shallow,deep,avg,median=(scores*np.where(b,-1.,1.)[:,None]).T
        rules=dict(deep=deep>0,order_agreement=(deep>0)&(avg>0)&(median>0),
                   added_history=(deep>0)&(shallow<=0),beats_both=(deep>0)&(shallow<=0)&(independent<=0),
                   above_margin=(deep>0)&(deep-shallow>conf),consensus_increment=(np.minimum(deep,avg)>0)&(deep-shallow>conf))
        votes[tag]={k:v&elig for k,v in rules.items()}
        accuracy[tag]=((scores[:n]>=0)==y[:,None]).mean(0).tolist()
    bank=list(votes.values())
    votes['majority']={k:np.stack([v[k] for v in bank]).sum(0)>=2 for k in bank[0]}
    def measure(v):
        return dict(**{k:count(v[:n],m,y!=b[:n]) for k,m in masks.items()},test=int(v[n:].sum()),
                    last435_test=int((v&hard)[n:].sum()))
    report={tag:{k:measure(v) for k,v in row.items()} for tag,row in votes.items()}
    report.update(accuracy=accuracy,method='Normalize a full class-specific manifest density in each of twelve field orders; '
        'use successively independent fields, one predecessor, or four predecessors. At every depth each observed contingency '
        'table shrinks to the shorter context. Combine the two class densities across orders before computing posterior odds. '
        'All three alternatives use the same records, smoothing and sets of field orders.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(accuracy,report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
