"""Jointly fit booking counts and conditional allocations with exact normalization."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/dec01_learn_neural_count_and_allocation'
REPORT=ROOT/'reports/nov23_matched_learning_curve/learn_neural_count_and_allocation_d01.json'
TAGS=('joint-count-16339','joint-count-76159','contiguous')
MODES=('count_only','allocation_only','joint')


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    with np.load(OUT/'design.npz') as archive:
        ids,y,x,group,folds,prior,trainable=[archive[k] for k in
                                           ('ids','y','x','group','folds','prior','trainable')]
    _,codes=np.unique(group,return_inverse=True)
    orders=np.split(np.argsort(codes,kind='stable'),np.cumsum(np.bincount(codes))[:-1])
    blocks={size:np.stack([rows for rows in orders if len(rows)==size])
            for size in sorted({len(rows) for rows in orders if len(rows)>1})}
    truth=torch.tensor(np.r_[y,np.zeros(len(x)-len(y),bool)].astype('int64'))
    logits=torch.tensor(prior,dtype=torch.float32)
    states={size:((np.arange(1<<size)[:,None]>>np.arange(size))&1) for size in blocks}

    class FactorizedBooking(nn.Module):
        def __init__(self,width):
            super().__init__()
            self.member=nn.Sequential(nn.Linear(width,32),nn.LayerNorm(32),nn.SiLU(),nn.Linear(32,24))
            self.booking=nn.Sequential(nn.Linear(49,24),nn.SiLU())
            self.count=nn.Linear(24,3)
            self.choose=nn.Sequential(nn.Linear(48,24),nn.SiLU(),nn.Linear(24,2))
            for head in (self.count,self.choose[-1]):
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)

        def distribution(self,features,offset,labels,mode):
            size=features.shape[1]
            values=self.member(features)
            centered=values-values.mean(1,keepdim=True)
            spread=centered.square().mean(1)
            logsize=torch.full((len(values),1),np.log1p(size),dtype=values.dtype)
            pooled=self.booking(torch.cat([values.mean(1),spread,logsize],dim=1))
            state=torch.tensor(states[size],dtype=features.dtype)
            counts=state.sum(1).long()
            possible=torch.arange(size+1)
            supports=counts[None,:]==possible[:,None]
            native=offset@state.T-F.softplus(offset).sum(1,keepdim=True)
            baseline=torch.logsumexp(native[:,None,:].masked_fill(~supports[None,:,:],-torch.inf),dim=2)
            delta=(possible[None,:]-offset.sigmoid().sum(1,keepdim=True))/np.sqrt(size)
            powers=torch.stack([delta,delta.square(),(possible[None,:].expand(len(values),-1)==0)|
                                  (possible[None,:].expand(len(values),-1)==size)],dim=2)
            count_delta=(self.count(pooled).tanh()[:,None,:]*powers).sum(2)
            count_prob=(baseline+count_delta).log_softmax(dim=1) if mode!='allocation_only' else baseline
            member_delta=self.choose(torch.cat([values,pooled[:,None,:].expand_as(values)],dim=2)).tanh()
            contrast=2*counts/size-1
            shifted=(member_delta[:,:,0]@state.T)+(member_delta[:,:,1]@state.T)*contrast
            full=native+shifted if mode!='count_only' else native
            conditional=full-torch.logsumexp(full[:,None,:].masked_fill(~supports[None,:,:],-torch.inf),dim=2)[:,counts]
            joint=conditional+count_prob[:,counts]
            state_id=labels@(1<<torch.arange(size))
            true_count=labels.sum(1)
            rows=torch.arange(len(values))
            penalty=.012*(member_delta.square().mean()+count_delta.square().mean())
            loss=-joint[rows,state_id].mean()+penalty
            marginal=joint.exp()@state
            if not torch.is_grad_enabled():
                torch.testing.assert_close(torch.logsumexp(joint,dim=1),torch.zeros(len(values)),atol=1.e-5,rtol=0)
                torch.testing.assert_close(marginal.sum(1),count_prob.exp()@possible.to(features.dtype),
                                           atol=1.e-5,rtol=1.e-5)
            return loss, marginal, -count_prob[rows,true_count], -joint[rows,state_id]

    for tag,fold in zip(TAGS,folds,strict=True):
        preds=np.full((len(ids),len(MODES)),np.nan)
        losses=np.full((len(ids),len(MODES),2),np.nan)
        for k in range(4):
            grow={size:v[trainable[v[:,0]] & (fold[v[:,0]]!=k)] for size,v in blocks.items()}
            ask={size:v[fold[v[:,0]]==k] for size,v in blocks.items()}
            train=np.concatenate([m.ravel() for m in grow.values()])
            validation=np.concatenate([m.ravel() for m in ask.values()])
            assert not np.isin(group[train],group[validation]).any()
            assert trainable[train].all()
            x_tensor=torch.tensor(((x-x[train].mean(0))/x[train].std(0).clip(.15)).clip(-5,5),dtype=torch.float32)
            for i,mode in enumerate(MODES):
                rng=np.random.default_rng(11861+k)
                torch.manual_seed(47153+k)
                model=FactorizedBooking(x.shape[1])
                optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.03)
                samples=[]
                for epoch in range(24):
                    batches=[v[sel] for v in grow.values() if len(v)
                             for sel in np.array_split(rng.permutation(len(v)),int(np.ceil(len(v)/72)))]
                    for j in rng.permutation(len(batches)):
                        m=batches[j]
                        loss,*_=model.distribution(x_tensor[m],logits[m],truth[m],mode)
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                    if epoch in (13,18,23):
                        snapshot=np.full((len(ids),3),np.nan)
                        with torch.no_grad():
                            for m in ask.values():
                                if not len(m):
                                    continue
                                _,p,count_loss,joint_loss=model.distribution(x_tensor[m],logits[m],truth[m],mode)
                                snapshot[m,0]=p.numpy()
                                snapshot[m,1]=count_loss.numpy()[:,None]
                                snapshot[m,2]=joint_loss.numpy()[:,None]
                        samples.append(snapshot[validation])
                average=np.mean(samples,axis=0)
                preds[validation,i]=average[:,0]
                losses[validation,i]=average[:,1:]
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,p=preds,losses=losses,fold=fold)
        print(tag,flush=True)


def run():
    import pandas as pd
    from age_hazard_evidence_n29 import ART, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load
    ids,y,parent,known,later,common,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    excluded=np.unique(group[:n][~known|later])
    trainable=(np.arange(len(ids))<n)&~np.isin(group,excluded)
    folds=[group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4) for tag in TAGS]
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        prior=np.where(parent,1.,-1.)*archive['conf'].clip(0.,8.)
    x=np.column_stack([*matrices(frame),prior])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz',ids=ids,y=y,x=x,group=group,folds=folds,prior=prior,trainable=trainable)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),__file__,'worker'],check=True)
    wrong=parent[:n]!=y
    scopes=dict(all=known,common=known&common[:n],unresolved=known&quiet[:n],late=later)
    def stats(mask):
        return {name:count(mask[:n],m,wrong) for name,m in scopes.items()}|{'test':int(mask[n:].sum())}
    results={}
    masks=[]
    each_order=~pd.Series(group).duplicated().to_numpy()
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(ids,archive['ids'])
            p=archive['p']
            available=np.isfinite(p[:,0])
            np.testing.assert_array_equal(np.isfinite(p).all(1),available)
            loss=archive['losses'][available & each_order & trainable].mean(0)
        a,b,c=(available[:,None]&((p>=.5)!=parent[:,None])).T
        rules=dict(count=a,allocation=b,joint=c,new_joint=c&~a&~b, corroborated=c&(a|b))
        masks.append(rules)
        results[tag]=dict(actions={name:stats(flag) for name,flag in rules.items()},
                          mean_snapshot_count_and_joint_log_loss=loss.tolist())
    results['repeated']={name:stats(np.stack([r[name] for r in masks]).sum(0)>=2) for name in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59199611,models=MODES,results=results,method=
        'Use a permutation-invariant neural summary of the booking to modify the count distribution. '
        'Normalize member assignments exactly conditional on each count, with a different learned '
        'ranking across possible counts. All arms share a fixed archived confidence proxy; test the '
        'distribution and allocation alone and together. Exclude all reserved late or incomplete-scoring '
        'bookings from training. Historical predictions used calibration labels in earlier releases. '
        'Report proper loss averaged over model snapshots and score their averaged passenger probabilities.'),
        indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    else:
        run()
