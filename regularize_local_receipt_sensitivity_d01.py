"""Train matched neural networks with random and worst-direction changes to positive charges."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/dec01_regularize_local_receipt_sensitivity'
REPORT=ROOT/'reports/nov23_matched_learning_curve/regularize_local_receipt_sensitivity_d01.json'
TAGS=('metric-84179','metric-73127','contiguous')
MODES=('ordinary','random','most_sensitive','fixed_total')


def worker():
    import torch
    from torch import nn
    from torch.nn import functional as F
    torch.set_num_threads(1)
    with np.load(OUT/'design.npz') as a:
        x=torch.from_numpy(a['other'])
        fees=torch.from_numpy(a['fees'])
        target=torch.from_numpy(a['y'].astype('float32'))
        ids,y,folds=a['ids'],a['y'],a['folds']
    missing=torch.isnan(fees)
    fees=fees.nan_to_num()
    def features(rows,delta):
        charge=fees[rows]*torch.exp(delta)
        log=torch.log1p(charge)
        total=charge.sum(1,keepdim=True)
        return torch.cat([x[rows], log/5, missing[rows], charge>0,torch.relu(log-5)/2,
                          torch.log1p(total)/6,charge/total.clamp_min(1)],dim=1)
    raw=features(np.arange(len(x)),torch.zeros_like(fees))
    for tag,fold in zip(TAGS,folds,strict=True):
        scores=np.full((len(x),len(MODES)),np.nan)
        for k in range(4):
            t=np.flatnonzero(fold[:len(y)]!=k)
            q=np.flatnonzero(fold==k)
            mean=raw[t].mean(0)
            sd=raw[t].std(0).clamp_min(.15)
            norm=lambda values: ((values-mean)/sd).clamp(-6,6)
            for j,mode in enumerate(MODES):
                rng=np.random.default_rng(32549+k)
                torch.manual_seed(45767+k)
                model=nn.Sequential(nn.Linear(raw.shape[1],80),nn.LayerNorm(80),nn.SiLU(),
                                    nn.Linear(80,40),nn.SiLU(),nn.Linear(40,1))
                opt=torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.02)
                snapshots=[]
                for epoch in range(18):
                    for batch in np.array_split(rng.permutation(t),int(np.ceil(len(t)/320))):
                        query=rng.choice(len(x),len(batch),replace=False)
                        noise=torch.from_numpy(rng.normal(size=(len(batch),5)).astype('float32'))
                        loss=F.binary_cross_entropy_with_logits(model(norm(raw[batch]))[:,0],target[batch])
                        if mode!='ordinary':
                            delta=torch.zeros_like(noise,requires_grad=True)
                            original=model(norm(features(query,delta)))[:,0]
                            gradient=torch.autograd.grad(original.sum(),delta)[0].detach()
                            direction=noise if mode=='random' else gradient
                            active=(fees[query]>0)
                            direction=direction*active
                            direction=.20*direction/direction.norm(dim=1,keepdim=True).clamp_min(1.e-9)
                            prob=original.detach().sigmoid()
                            for step in (-direction,direction):
                                if mode=='fixed_total':
                                    amount=fees[query]
                                    ratio=amount.sum(1,keepdim=True)/(amount*step.exp()).sum(1,keepdim=True).clamp_min(1.e-10)
                                    step=step+torch.where(active,ratio.clamp_min(1.e-10).log(),0.)
                                perturbed=model(norm(features(query,step)))[:,0]
                                # Soft-label cross entropy differs from KL by a constant independent of parameters.
                                loss=loss+2*F.binary_cross_entropy_with_logits(perturbed,prob)
                        opt.zero_grad()
                        loss.backward()
                        opt.step()
                    if epoch in (11,14,17):
                        with torch.no_grad():
                            snapshots.append(model(norm(raw[q]))[:,0].sigmoid().numpy())
                scores[q,j]=np.mean(snapshots,axis=0)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores)
        print(tag,flush=True)


def run():
    import pandas as pd
    from age_hazard_evidence_n29 import FEES, count
    from blind_neural_kernel_benchmark_d01 import allocation
    from inventory_support_model_disagreements_d01 import OUT as HISTORY
    from paired_view_interactions_n28 import matrices
    from six_scored_releases_d01 import load
    ids,y,b,known,later,six,_=load()
    n=len(y)
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    group=frame.PassengerId.str[:4].astype(int).to_numpy()
    folds=[group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4) for tag in TAGS]
    for fold in folds:
        for k in range(4):
            assert not np.isin(group[fold==k],group[:n][fold[:n]!=k]).any()
    reg,_,berth,party=matrices(frame)
    other=np.column_stack([reg,berth,party]).astype('float32')
    fees=frame[FEES].to_numpy('float32')
    paid=(fees>0).any(1)
    mixed=(fees[:,[1,2]]>0).any(1)&(fees[:,[0,3,4]]>0).any(1)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz',ids=ids,y=y,folds=np.stack(folds),other=other,fees=fees)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),__file__,'worker'],check=True)
    with np.load(HISTORY/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        quiet=six&~a['votes'].any(1)
    wrong=y!=b[:n]
    def stats(v):
        areas=dict(all=known,shared=known&six[:n],quiet=known&quiet[:n],mixed=known&mixed[:n],late=known&later)
        return {s:count(v[:n],m,wrong) for s,m in areas.items()}|{'test':int(v[n:].sum())}
    results={}
    plans=[]
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            scores=a['scores']
        ordinary,random,worst,fixed=((scores>=.5)!=b[:,None]).T
        rules=dict(random_changes=paid&random&~ordinary,adversarial_changes=paid&worst&~ordinary,
                   unique_to_gradient=paid&worst&~random&~ordinary,
                   both_constraints=paid&fixed&worst&~ordinary,
                   fixed_total_only=mixed&fixed&~worst&~ordinary)
        plans.append(rules)
        results[tag]=dict(correct={key:int((known&((scores[:n,i]>=.5)==y)).sum()) for i,key in enumerate(MODES)},
                          actions={key:stats(v) for key,v in rules.items()})
    results['repeated']={key:stats(np.stack([r[key] for r in plans]).sum(0)>=2) for key in plans[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Train identical neural classifiers on whole-booking splits. Perturb positive billed amounts in '
        'log space with radius .20, recomputing personal charge totals, shares and hinge features. Compare '
        'ordinary training, random directions, strongest local logit direction, and the latter rescaled to '
        'preserve total spending. Penalize prediction changes in both directions on unlabeled inputs. '
        'Missing/zero status and companion records stay fixed. Query outcomes are excluded from all fits.'
    ),indent=2)+'\n')
    print(results['repeated'],flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    else:
        run()
