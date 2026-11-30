"""Give a frozen tabular transformer disjoint-booking evidence about manifest field relationships."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/nov30_tabicl_pair_evidence'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/tabicl_pair_evidence_n30.json'
TAGS = ('random', 'ordered', '30617')


def summarize(z):
    # order: route and cabin, traveller/booking, receipt. The source encoder lists
    # all 14 marginal log odds, then pairs in lower-triangular row order.
    kinds = np.array([0,0,1,1,0,0,1,1,2,2,2,2,2,0])
    a,b = np.tril_indices(len(kinds), -1)
    assert z.shape[1] == len(kinds)+len(a)
    pairs = z[:,len(kinds):]
    cols = [z[:,:len(kinds)][:,kinds==c].mean(1) for c in range(3)]
    for i in range(3):
        for j in range(i+1):
            use = ((kinds[a]==i)&(kinds[b]==j)) | ((kinds[a]==j)&(kinds[b]==i))
            v = pairs[:,use]
            cols.extend((v.mean(1), (v.max(1)+v.min(1))/2))
    return np.column_stack(cols)


def prepare():
    from crossfit_pairwise_manifest_evidence_n30 import OUT as SOURCE, encode, fields
    from conditional_spending_tabicl_n28 import raw13
    from four_tied_releases_n30 import data
    from locate_unrecovered_passengers_n30 import inventory
    f,y,_,ids,folds,conf,base,masks,_,same = data()
    n = len(y)
    g = f.PassengerId.str[:4].to_numpy()
    idx = pd.Index(ids)
    x = fields(f)
    sizes = x.max(0)+1
    b = base['random']
    agree = same['random'] & same['ordered'] & (b==base['ordered'])
    silent,covered = inventory(f,y,ids,folds,conf,base)
    OUT.mkdir(exist_ok=True)
    raw13(f.drop(columns=['Name','Transported'], errors='ignore')).to_pickle(OUT/'features.pkl')
    np.savez_compressed(OUT/'reference.npz',ids=ids,y=y,incumbent=b,eligible=agree,
                        persistent=silent & ~covered & agree[:n],all=masks['random']['all'],
                        later=masks['random']['new_orders'],conf=conf)
    for tag in TAGS:
        for k in range(8):
            with np.load(SOURCE/f'{tag}_{k}.npz') as z:
                t=z['t']; q=idx.get_indexer(z['ids'])
                np.testing.assert_array_equal(z['labels'],y[t])
            assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            order=np.unique(g[t])
            rng=np.random.default_rng(40311+k)
            # Randomly sample bookings so passengers from one booking stay together.
            perm=rng.permutation(order)
            _,membership=np.unique(g[t],return_inverse=True)
            size=np.bincount(membership)
            end=np.searchsorted(size[np.searchsorted(order,perm)].cumsum(),1536)+1
            support=t[np.isin(g[t],perm[:end])]
            donors=t[~np.isin(g[t],perm[:end])]
            assert not np.isin(g[donors],g[np.r_[support,q]]).any()
            evidence=summarize(encode(x,sizes,y,donors,np.r_[support,q]))
            np.savez_compressed(OUT/f'input_{tag}_{k}.npz',support=support,q=q,ids=ids[q],evidence=evidence,
                                support_labels=y[support],donors=donors)


def predict():
    import hashlib
    import torch
    from tabicl_routed_context_n23 import WEIGHT, DIGEST, TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    raw=pd.read_pickle(OUT/'features.pkl')
    for tag in TAGS:
        for k in range(8):
            path=OUT/f'pred_{tag}_{k}.npz'
            with np.load(OUT/f'input_{tag}_{k}.npz') as z:
                support=z['support'];q=z['q'];y=z['support_labels'];ids=z['ids']
                if path.exists():
                    with np.load(path) as old:
                        np.testing.assert_array_equal(old['ids'],ids)
                        np.testing.assert_array_equal(old['support'],support)
                        np.testing.assert_array_equal(old['y'],y)
                    continue
                rows=np.r_[support,q]
                basic=raw.iloc[rows].reset_index(drop=True)
                extra=pd.DataFrame(z['evidence'],columns=[f'Dependence{j}' for j in range(z['evidence'].shape[1])])
                preds=[]
                for x in (basic,pd.concat([basic,extra],axis=1)):
                    model=TabICLClassifier(n_estimators=2,model_path=WEIGHT,allow_auto_download=False,
                              device='cpu',batch_size=1,n_jobs=2,random_state=40311+k,
                              kv_cache=False,use_amp=False,use_fa3=False)
                    model.fit(x.iloc[:len(support)],y)
                    preds.append(model.predict_proba(x.iloc[len(support):])[:,1])
                np.savez_compressed(path,ids=ids,support=support,y=y,scores=np.column_stack(preds))
                print(tag,k,flush=True)


def report():
    from scipy.special import logit
    from age_hazard_evidence_n29 import count
    with np.load(OUT/'reference.npz') as z:
        y=z['y'];b=z['incumbent'];idx=pd.Index(z['ids']);scope=z['eligible'];conf=z['conf']
        masks={k:z[k] for k in ['all','later','persistent']}
    votes={};acc={}
    for tag in TAGS:
        values=np.full((len(b),2),np.nan)
        for k in range(8):
            with np.load(OUT/f'pred_{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids']);assert (q>=0).all() and np.isnan(values[q]).all()
                values[q]=z['scores']
        assert np.isfinite(values).all()
        acc[tag]=((values[:len(y)]>=.5)==y[:,None]).mean(0).tolist()
        plain,rich=(logit(values.clip(.001,.999))*np.where(b,-1.,1.)[:,None]).T
        votes[tag]=dict(raw=scope&(plain>0), enriched=scope&(rich>0),
                        crossing=scope&(rich>0)&(plain<=0), increment=scope&(rich>0)&(rich-plain>conf))
    votes['majority']={k:np.stack([v[k] for v in votes.values()]).sum(0)>=2 for k in votes[TAGS[0]]}
    def measure(v):
        return dict(**{k:count(v[:len(y)],m,b[:len(y)]!=y) for k,m in masks.items()},test=int(v[len(y):].sum()))
    rows={tag:{k:measure(v) for k,v in bank.items()} for tag,bank in votes.items()}
    REPORT.write_text(json.dumps(dict(accuracy=acc,results=rows,method='Matched TabICLv2 raw and pair evidence arms. '
             'Fifteen auxiliary statistics summarize marginal and pairwise likelihoods from fully separate donor bookings. '
             'Transformer support and evaluation bookings are also disjoint.'),indent=2)+'\n')
    print(rows['majority'],flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=('prepare','predict','report'))
    {'prepare':prepare,'predict':predict,'report':report}[parser.parse_args().stage]()
