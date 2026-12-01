"""Compare fixed-size TabICL demonstration sets chosen near the query's manifest segment."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/dec01_compare_local_manifest_contexts'
REPORT = ROOT/'reports/nov23_matched_learning_curve/compare_local_manifest_contexts_d01.json'
TAGS = ('d01-blocks-57881','d01-blocks-27103','contiguous')


def choose(ordered, counts, target):
    # Whole orders are kept up to the closest achievable support size.
    sums = counts[ordered].cumsum()
    end = np.argmin(np.abs(sums-target))+1
    return ordered[:end]


def predict():
    import torch
    from tabicl_routed_context_n23 import DIGEST,WEIGHT,TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    raw = pd.read_pickle(OUT/'features.pkl')
    with np.load(OUT/'design.npz') as a:
        ids,y,folds,tiles,groups = [a[k] for k in ('ids','y','folds','tiles','groups')]
    for j,(tag,fold) in enumerate(zip(TAGS,folds,strict=True)):
        for k in range(4):
            t = np.flatnonzero(fold[:len(y)]!=k)
            orders,code,sizes = np.unique(groups[t],return_inverse=True,return_counts=True)
            rng = np.random.default_rng(71617+73*j+k)
            random = choose(rng.permutation(len(orders)),sizes,768)
            for tile in range(4):
                q = np.flatnonzero((fold==k)&(tiles==tile))
                if not len(q):
                    continue
                path = OUT/f'{tag}_{k}_{tile}.npz'
                center = np.median(groups[tiles==tile])
                nearest = choose(np.argsort(np.abs(orders-center),kind='stable'),sizes,768)
                mid = choose(np.argsort(np.abs(orders-center),kind='stable'),sizes,384)
                others = random[~np.isin(random,mid)]
                mix = np.r_[mid,choose(others,sizes,768-sizes[mid].sum())]
                supports = [t[np.isin(code,subset)] for subset in (random,nearest,mix)]
                if path.exists():
                    with np.load(path) as prev:
                        np.testing.assert_array_equal(prev['ids'],ids[q])
                        for c,s in enumerate(supports):
                            np.testing.assert_array_equal(prev[f'train{c}'],s)
                            np.testing.assert_array_equal(prev[f'y{c}'],y[s])
                    continue
                columns = []
                for s in supports:
                    assert not np.isin(groups[q],groups[s]).any()
                    model = TabICLClassifier(n_estimators=1,model_path=WEIGHT,allow_auto_download=False,device='cpu',
                              batch_size=1,n_jobs=2,random_state=3911,kv_cache=False,use_amp=False,use_fa3=False)
                    model.fit(raw.iloc[s],y[s])
                    columns.append(model.predict_proba(raw.iloc[q])[:,1])
                np.savez_compressed(path,ids=ids[q],q=q,p=np.stack(columns,axis=1),
                    **{f'train{i}':s for i,s in enumerate(supports)},**{f'y{i}':y[s] for i,s in enumerate(supports)})
            print(tag,k,flush=True)


def run():
    from age_hazard_evidence_n29 import count
    from conditional_spending_tabicl_n28 import raw13
    from five_scored_releases_d01 import load
    from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
    from route_by_observed_berth_support_d01 import OUT as GEO
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    unique,rank = np.unique(groups,return_inverse=True)
    tiles = np.minimum(3,rank*4//len(unique))
    OUT.mkdir(exist_ok=True)
    raw13(frame.drop(columns=['Name','Transported'])).to_pickle(OUT/'features.pkl')
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        remaining = a['new']
    active,folds = [],[]
    for tag in TAGS:
        with np.load(GEO/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            active.append(a['active'])
            folds.append(a['fold'])
    np.savez_compressed(OUT/'design.npz',ids=ids,y=y,groups=groups,tiles=tiles,folds=np.stack(folds))
    subprocess.run([str(ROOT/'.venv-tabpfn/bin/python'),__file__,'worker'],check=True)
    def score(v):
        wrong = b[:n]!=y
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),
                    unresolved=count(v[:n],known&remaining[:n],wrong),test=int(v[n:].sum()),
                    test_unresolved=int((remaining[n:]&v[n:]).sum()))
    partitions = {}
    plans = []
    for tag,fold,available in zip(TAGS,folds,active,strict=True):
        p = np.full((len(ids),3),np.nan)
        for k in range(4):
            for tile in range(4):
                q = np.flatnonzero((fold==k)&(tiles==tile))
                if len(q):
                    with np.load(OUT/f'{tag}_{k}_{tile}.npz') as a:
                        np.testing.assert_array_equal(ids[q],a['ids'])
                        p[q] = a['p']
        assert np.isfinite(p).all()
        random,local,mixture = (p>=.5).T
        crossed = (random==b)&(local!=b)
        rules = dict(local=local!=b, local_cross=crossed, mixed_cross=(random==b)&(mixture!=b),
                     confirmed=crossed&(mixture!=b),bracketed=crossed&(mixture!=b)&available)
        plans.append(rules)
        partitions[tag] = dict(correct=((p[:n]>=.5)==y[:,None]).sum(0).tolist(),
                 accuracy_inside=((p[:n][available[:n]]>=.5)==y[available[:n],None]).mean(0).tolist(),
                 actions={k:score(m) for k,m in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,p=p,active=available,fold=fold)
    repeated = {k:score(np.stack([z[k] for z in plans]).sum(0)>=2) for k in plans[0]}
    REPORT.write_text(json.dumps(dict(partitions=partitions,repeated=repeated,
            method='Divide the unlabelled ordered manifest into four equal ranges of bookings. For each '
            'outer fold supply frozen TabICLv2 only other complete labelled bookings. Compare approximately '
            '768 randomly selected passengers with the same budget nearest to the segment center or a mix '
            'of nearby and global bookings. Controls share feature schema, checkpoint and inference seed. '
            'Bracketing uses training coverage in the matching deck and ship side.'),indent=2)+'\n')
    print(partitions,repeated,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        predict()
    else:
        run()
