"""Compare nonlinear models fine-tuned on smooth accuracy and classification loss."""
from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/dec01_train_neural_accuracy_boundary'
REPORT = ROOT/'reports/nov23_matched_learning_curve/train_neural_accuracy_boundary_d01.json'
TAGS = ('boundary-13903','boundary-81551','contiguous')
MODES = ('logistic','focal','smooth_accuracy','accuracy_with_logistic_tail')


def batches(size, rng):
    return np.array_split(rng.permutation(size), int(np.ceil(size/256)))


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.set_num_threads(1)
    with np.load(OUT/'design.npz') as data:
        ids,y,raw,groups,folds,early=[data[k] for k in ('ids','y','x','group','folds','early')]
    target=torch.tensor(y.astype('float32')*2-1)
    for tag,fold in zip(TAGS,folds,strict=True):
        scores=np.full((len(ids),len(MODES)),np.nan)
        wip=np.full(len(ids),np.nan)
        for k in range(4):
            train=np.flatnonzero(early&(fold[:len(y)]!=k))
            query=np.flatnonzero(fold==k)
            assert not np.isin(groups[train],groups[query]).any()
            standardized=((raw-raw[train].mean(0))/np.maximum(raw[train].std(0),.15)).clip(-5,5)
            x=torch.tensor(standardized,dtype=torch.float32)
            train_x=x[train]
            train_y=target[train]
            torch.manual_seed(91121+k)
            model=nn.Sequential(nn.Linear(x.shape[1],96),nn.LayerNorm(96),nn.SiLU(),
                                nn.Linear(96,48),nn.LayerNorm(48),nn.SiLU(),nn.Linear(48,1))
            optimizer=torch.optim.AdamW(model.parameters(),lr=.0014,weight_decay=.02)
            native=np.random.default_rng(24683+k)
            for _ in range(14):
                for batch in batches(len(train),native):
                    margin=train_y[batch]*model(train_x[batch]).flatten()
                    loss=F.softplus(-margin).mean()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
            with torch.no_grad():
                wip[query]=model(x[query]).flatten().numpy()
            initial=deepcopy(model.state_dict())
            for j,mode in enumerate(MODES):
                model.load_state_dict(initial)
                optimizer=torch.optim.AdamW(model.parameters(),lr=.00065,weight_decay=.025)
                rng=np.random.default_rng(55411+k)
                snapshots=[]
                for epoch in range(12):
                    # Gradually restrict the width over which a passenger affects
                    # the approximate count of incorrect predictions.
                    temperature = 1 - .55*min(epoch/7,1)
                    for batch in batches(len(train),rng):
                        margin=train_y[batch]*model(train_x[batch]).flatten()
                        ordinary=F.softplus(-margin)
                        if mode=='logistic':
                            loss=ordinary
                        elif mode=='focal':
                            loss=2*ordinary*torch.sigmoid(-margin).square()
                        else:
                            smooth=2*temperature*torch.sigmoid(-margin/temperature)
                            loss=smooth if mode=='smooth_accuracy' else .75*smooth+.25*ordinary
                        optimizer.zero_grad()
                        loss.mean().backward()
                        optimizer.step()
                    if epoch in (7,9,11):
                        with torch.no_grad():
                            snapshots.append(model(x[query]).flatten().numpy())
                scores[query,j]=np.mean(snapshots,axis=0)
        assert np.isfinite(wip).all() and np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores,warmup=wip)
        print(tag,flush=True)


def run():
    import pandas as pd
    from age_hazard_evidence_n29 import FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from paired_view_interactions_n28 import matrices
    from scored_missing_receipts_d01 import load

    ids,y,parent,known,later,same,quiet,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    early=~np.isin(group[:n],np.unique(group[:n][later]))
    folds=[group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4) for tag in TAGS]
    x=np.column_stack(matrices(frame))
    spent=frame[FEES].gt(0).to_numpy()
    zero=~spent.any(1)&parent
    mixed=spent[:,[1,2]].any(1)&spent[:,[0,3,4]].any(1)&~parent
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz',ids=ids,y=y,x=x,group=group,early=early,folds=np.stack(folds))
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),__file__,'worker'],check=True)
    wrong=y!=parent[:n]
    def stats(flag):
        regions=dict(all=known,common=known&same[:n],persistent=known&quiet[:n],
                     zero=known&zero[:n],mixed=known&mixed[:n],late=later)
        return {key:count(flag[:n],mask,wrong) for key,mask in regions.items()} | {'test':int(flag[n:].sum())}
    results={}
    masks=[]
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as data:
            np.testing.assert_array_equal(ids,data['ids'])
            scores=data['scores']
            warmup=data['warmup']
        pred=scores>=0
        plain,focal,smooth,hybrid=(pred!=parent[:,None]).T
        strategy=dict(smooth=smooth, smooth_only=smooth&~plain, hybrid_only=hybrid&~plain,
                      both_objectives=smooth&hybrid&~plain, unique_to_accuracy=smooth&hybrid&~plain&~focal)
        masks.append(strategy)
        results[tag]=dict(native=dict(warmup=int(((warmup[:n]>=0)==y)[known].sum()),
                              outcomes=dict(zip(MODES,(pred[:n][known]==y[known,None]).sum(0).tolist(),strict=True))),
                          rules={key:stats(flag) for key,flag in strategy.items()})
    repeated={key:np.stack([m[key] for m in masks]).sum(0)>=2 for key in masks[0]}
    results['repeated']={key:stats(flag) for key,flag in repeated.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**repeated)
    REPORT.write_text(json.dumps(dict(reference=59199611,results=results,method=
        'Start four arms from the same neural classifier trained with cross entropy. Continue with the '
        'same batch order and compare logistic, focal, bounded smooth error count, and a mixture with '
        'a logistic tail for larger classification mistakes. Evaluate all previously unknown labels '
        'by whole booking. Reserved later bookings never train a model. Local labels and partitions '
        'have been studied before and selected earlier releases.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    else:
        run()
