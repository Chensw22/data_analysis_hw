"""Check whether dependence on manifest position accounts for loss on continuous blocks of bookings."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
DESIGN = ROOT/'artifacts/dec01_manifest_block_replacements/design.npz'
OUT = ROOT/'artifacts/dec01_suppress_manifest_order_shortcuts'
REPORT = ROOT/'reports/nov23_matched_learning_curve/suppress_manifest_order_shortcuts_d01.json'
TAGS = ('d01-blocks-57881','d01-blocks-27103','contiguous')
MODES = ('ordinary','masked_berth_number','adversarial','predict_order','shuffled_adversary')


def train(x,y,order,t,q,indices,shuffle,seed):
    import torch
    from torch import nn
    from torch.nn import functional as F
    xx = ((x-x[t].mean(0))/np.maximum(x[t].std(0),.15)).clip(-5,5).astype('float32')
    target = torch.tensor(y.astype('float32'))
    n_domain = int(order.max())+1
    outputs = []
    for mode in MODES:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        features = torch.tensor(xx)
        if mode=='masked_berth_number':
            features[:,indices] = 0
        target_zone = torch.from_numpy(shuffle if mode=='shuffled_adversary' else order)
        encoder = nn.Sequential(nn.Linear(x.shape[1],80),nn.LayerNorm(80),nn.SiLU(),nn.Linear(80,40),nn.SiLU())
        transport = nn.Linear(40,1)
        location = nn.Linear(40,n_domain)
        model = nn.ModuleList([encoder,transport,location])
        opt = torch.optim.AdamW(model.parameters(),lr=.0017,weight_decay=.02)
        snapshots = []
        for epoch in range(18):
            batches = np.array_split(rng.permutation(t),int(np.ceil(len(t)/320)))
            for batch in batches:
                # Zone labels come from public order numbers for all rows; no held passenger outcome is queried.
                pool = rng.choice(len(x),size=len(batch),replace=False)
                h = encoder(features[pool])
                backward = -min(1.,(epoch+1)/5) if mode in ('adversarial','shuffled_adversary') else 1.
                reversed_h = h.detach()+backward*(h-h.detach())
                aux = F.cross_entropy(location(reversed_h),target_zone[pool])
                pred = transport(encoder(features[batch])).ravel()
                loss = F.binary_cross_entropy_with_logits(pred,target[batch])
                if mode in ('adversarial','predict_order','shuffled_adversary'):
                    loss = loss+.35*aux
                opt.zero_grad()
                loss.backward()
                opt.step()
            if epoch>=14:
                with torch.no_grad():
                    snapshots.append(torch.sigmoid(transport(encoder(features[q])).ravel()).numpy().copy())
        outputs.append(np.mean(snapshots,axis=0))
    return np.stack(outputs,axis=1)


def worker():
    import torch
    torch.set_num_threads(1)
    with np.load(DESIGN) as a:
        ids,y,x,g,edges,folds = [a[k] for k in ('ids','y','x','group','edges','folds')]
    # The four positional spatial terms precede the missing-cabin flag and cabin occupancy.
    numeric = np.arange(edges[3]-6,edges[3]-2)
    order,rank = np.unique(g,return_inverse=True)
    zone = np.minimum(7,8*rank//len(order))
    sham_zone = np.random.default_rng(53501).permutation(np.minimum(7,8*np.arange(len(order))//len(order)))[rank]
    for i,(tag,fold) in enumerate(zip(TAGS,folds,strict=True)):
        scores = np.full((len(ids),len(MODES)),np.nan)
        for k in range(4):
            t = np.flatnonzero(fold[:len(y)]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(g[t],g[q]).any()
            scores[q] = train(x,y,zone,t,q,numeric,sham_zone,60937+i*4+k)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,zone=zone,fold=fold)
        print(tag,((scores[:len(y)]>=.5)==y[:,None]).sum(0),flush=True)


def run():
    import pandas as pd
    from age_hazard_evidence_n29 import count
    from five_scored_releases_d01 import load
    from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(DESIGN) as a:
        np.testing.assert_array_equal(ids,a['ids'])
        cabin = np.asarray(pd.to_numeric(f.Cabin.str.split('/').str[1]).fillna(-100))/1000
        np.testing.assert_allclose(a['x'][:,a['edges'][3]-6],cabin)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        remaining = a['new']
    OUT.mkdir(exist_ok=True)
    subprocess.run([str(ROOT/'.venv-neural/bin/python'),__file__,'worker'],check=True)
    def summary(mask):
        wrong = b[:n]!=y
        return dict(all=count(mask[:n],known,wrong),later=count(mask[:n],later,wrong),
                    unresolved=count(mask[:n],known&remaining[:n],wrong),test=int(mask[n:].sum()),
                    unresolved_test=int((mask[n:]&remaining[n:]).sum()))
    plans = []
    report = {}
    for tag in TAGS:
        with np.load(OUT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            p = a['scores']
            fold = a['fold']
        votes = p>=.5
        base,hidden,regular,location,shuffled = (votes!=b[:,None]).T
        rules = dict(masked=hidden&~base,adversarial=regular&~base,corroborated=regular&hidden&~base,
                     specific=regular&~base&~location&~shuffled)
        plans.append(rules)
        correct = votes[:n]==y[:,None]
        report[tag] = dict(correct=correct.sum(0).tolist(),
                           correct_by_fold=[correct[fold[:n]==k].sum(0).tolist() for k in range(4)],
                           changes={k:summary(v) for k,v in rules.items()})
    repeated = {key:summary(np.stack([p[key] for p in plans]).sum(0)>=2) for key in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=report,repeated=repeated,modes=MODES,
        method='Remove only numerical berth position, or reverse the gradient of predicting eight order '
        'number bands. Train an ordinary positive auxiliary objective and a reversed shuffled-booking-zone '
        'objective as controls. The auxiliary objective sees raw labelled and unlabelled manifest positions '
        'transductively but does not see held-out transport outcomes. All five arms share architecture, '
        'initialization, batch order, outcome training labels and training budget.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        worker()
    else:
        run()
