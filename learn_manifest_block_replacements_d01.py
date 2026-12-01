"""Train a passenger encoder jointly on transport and detecting plausible swapped manifest blocks."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/dec01_manifest_block_replacements'
REPORT = ROOT/'reports/nov23_matched_learning_curve/learn_manifest_block_replacements_d01.json'
TAGS = ('d01-blocks-57881','d01-blocks-27103','contiguous')


def synthetic(x, rows, group, strata, edges, rng):
    """Swap one entire block within strata, using only other bookings for donor values."""
    order = rng.permutation(rows)
    donor = order.copy()
    for cell in np.unique(strata[order]):
        positions = np.flatnonzero(strata[order]==cell)
        same = group[order[positions]]
        sort = np.argsort(same,kind='stable')
        members = positions[sort]
        _,counts = np.unique(same,return_counts=True)
        maximum = int(counts.max())
        if 2*maximum<=len(members):
            delta = rng.integers(maximum,len(members)-maximum+1)
            donor[members] = order[np.roll(members,delta)]
    assigned = rng.integers(0,len(edges),len(order))
    data = x[order].copy()
    for j,(start,stop) in enumerate(zip(edges[:-1],edges[1:]),1):
        take = np.flatnonzero(assigned==j)
        data[take,start:stop] = x[donor[take],start:stop]
    # Identical observed records are classified as intact.
    assigned[~(data!=x[order]).any(1)] = 0
    return data,assigned


def train_fold(x, y, t, q, support, group, strata, edges, seed):
    import torch
    from torch import nn
    from torch.nn import functional as F
    scaled = ((x-x[t].mean(0))/np.maximum(x[t].std(0),.15)).clip(-5,5).astype('float32')
    features = torch.from_numpy(scaled)
    labels = torch.from_numpy(y.astype('float32'))
    eval_x,eval_y = synthetic(scaled,q,group,strata,edges,np.random.default_rng(seed+13))
    predictions = []
    diagnostic = []
    for model_type in ('outcome','multitask','shuffled_target'):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        encoder = nn.Sequential(nn.Linear(x.shape[1],80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,40),nn.SiLU())
        transport = nn.Linear(40,1)
        which = nn.Linear(40,len(edges))
        model = nn.ModuleList([encoder,transport,which])
        optimizer = torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.02)
        saved = []
        for epoch in range(18):
            sx,sy = synthetic(scaled,support,group,strata,edges,rng)
            shuffled = rng.permutation(sy)
            aux_y = torch.from_numpy(shuffled if model_type=='shuffled_target' else sy)
            aux_x = torch.from_numpy(sx)
            aux_order = rng.permutation(len(sx))
            batches = np.array_split(rng.permutation(t),int(np.ceil(len(t)/320)))
            for step,batch in enumerate(batches):
                rows = aux_order[step*320:step*320+len(batch)]
                outcome = F.binary_cross_entropy_with_logits(transport(encoder(features[batch])).ravel(),labels[batch])
                auxiliary = F.cross_entropy(which(encoder(aux_x[rows])),aux_y[rows])
                loss = outcome + (0 if model_type=='outcome' else .35)*auxiliary
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch>=14:
                with torch.no_grad():
                    saved.append(torch.sigmoid(transport(encoder(features[q])).ravel()).numpy().copy())
        with torch.no_grad():
            classified = which(encoder(torch.from_numpy(eval_x))).argmax(1).numpy()
        diagnostic.append(float(np.mean([(classified[eval_y==i]==i).mean() for i in np.unique(eval_y)])))
        predictions.append(np.mean(saved,axis=0))
    return np.stack(predictions,axis=1),diagnostic


def worker():
    import torch
    torch.set_num_threads(1)
    with np.load(OUT/'design.npz') as a:
        ids,y,x,group,strata,edges,folds = [a[k] for k in ('ids','y','x','group','strata','edges','folds')]
    for pos,(tag,fold) in enumerate(zip(TAGS,folds,strict=True)):
        p = np.full((len(ids),3),np.nan)
        diagnostics = []
        for k in range(4):
            t = np.flatnonzero(fold[:len(y)]!=k)
            q = np.flatnonzero(fold==k)
            support = np.flatnonzero(fold!=k)
            assert not np.isin(group[support],group[q]).any()
            p[q],acc = train_fold(x,y,t,q,support,group,strata,edges,60937+pos*4+k)
            diagnostics.append(acc)
        assert np.isfinite(p).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,p=p,diagnostics=diagnostics)
        print(tag,((p[:len(y)]>=.5)==y[:,None]).sum(0),flush=True)


def run():
    import pandas as pd
    from age_hazard_evidence_n29 import FEES,count
    from blind_neural_kernel_benchmark_d01 import allocation
    from five_scored_releases_d01 import load
    from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
    from paired_view_interactions_n28 import matrices
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    ids,y,base,known,later,_,_ = load()
    n = len(y)
    np.testing.assert_array_equal(ids,frame.PassengerId.to_numpy(str))
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        unseen = a['new']
    views = matrices(frame)
    group = frame.PassengerId.str[:4]
    paid = frame[FEES].gt(0).to_numpy()
    strata = (paid.any(1).astype(int)+2*frame.CryoSleep.eq(True).to_numpy()+
              4*group.map(group.value_counts()).gt(1).to_numpy())
    group = group.to_numpy(str)
    order,rank = np.unique(group,return_inverse=True)
    folds = np.stack([allocation(group,TAGS[0],4),allocation(group,TAGS[1],4),np.minimum(3,4*rank//len(order))])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'design.npz',ids=ids,y=y,x=np.column_stack(views),group=group,strata=strata,
                        edges=np.r_[0,np.cumsum([v.shape[1] for v in views])],folds=folds)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),__file__,'worker'],check=True)
    def score(v):
        wrong = y!=base[:n]
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),
                    unresolved=count(v[:n],known&unseen[:n],wrong),test=int(v[n:].sum()),
                    test_unresolved=int((v[n:]&unseen[n:]).sum()))
    partitions = {}
    plans = []
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            prob = a['p']
            diagnostics = a['diagnostics']
        votes = prob>=.5
        plain,real,sham = (votes!=base[:,None]).T
        rules = dict(joint=real,new=real&~plain,control_excluded=real&~plain&~sham)
        plans.append(rules)
        partitions[tag] = dict(correct=(votes[:n]==y[:,None]).sum(0).tolist(),
                               auxiliary_balanced_accuracy=diagnostics.mean(0).tolist(),actions={k:score(v) for k,v in rules.items()})
    repeated = {k:score(np.stack([p[k] for p in plans]).sum(0)>=2) for k in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=partitions,repeated=repeated,
        method='Use the same supervised MLP and paired optimization budget with a second head identifying '
        'which block was replaced by a different booking. Donors match sleep, any spend and solo status. '
        'Auxiliary samples use only bookings outside the outer evaluation fold, including their unlabelled '
        'members. Compare supervised only and shuffled auxiliary targets with identical inputs. '
        'A swap that leaves a block identical is treated as intact.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    else:
        run()
