"""Use disjoint in-context demonstrations to decide whether a proposed incumbent correction is reliable."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT/'artifacts/dec01_adjudicate_spatial_model_errors'
REPORT = ROOT/'reports/nov23_matched_learning_curve/adjudicate_spatial_model_errors_d01.json'
TAGS = ('d01-blocks-57881','d01-blocks-27103','contiguous')


def predict():
    import torch
    from tabicl_routed_context_n23 import DIGEST,WEIGHT,TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    with np.load(OUT/'reference.npz') as a:
        y,b,known,later,ids,g = [a[k] for k in ('y','parent','known','later','ids','groups')]
    n = len(y)
    early = np.r_[known&~later,np.zeros(len(ids)-n,bool)]
    frame = pd.read_pickle(OUT/'features.pkl')
    for tag in TAGS:
        with np.load(OUT/f'input_{tag}.npz') as a:
            fold,inner,plain,updated,support = [a[k] for k in ('fold','inner','plain','candidate','support')]
            np.testing.assert_array_equal(ids,a['ids'])
        baseline = frame.assign(PlainFoundation=plain[:,0],PlainNeural=plain[:,1],PlainTree=plain[:,2])
        augmented = baseline.assign(FoundationChange=updated[:,0]-plain[:,0],NeuralChange=updated[:,1]-plain[:,1],
                                    TreeChange=updated[:,2]-plain[:,2],BerthSupport=support)
        scores = np.full((len(ids),3),np.nan)
        for k in range(4):
            for j in range(2):
                t = np.flatnonzero(early&(fold==k)&(inner!=j))
                q = np.flatnonzero((fold==k)&(inner==j))
                assert not np.isin(g[t],g[q]).any()
                for col,(x,labels) in enumerate(((baseline,y[t]!=b[t]),(augmented,y[t]!=b[t]),(augmented,y[t]))):
                    model=TabICLClassifier(n_estimators=1,model_path=WEIGHT,allow_auto_download=False,device='cpu',
                              batch_size=1,n_jobs=2,random_state=8273,kv_cache=False,use_amp=False,use_fa3=False)
                    model.fit(x.iloc[t],labels)
                    prob = model.predict_proba(x.iloc[q])[:,1]
                    scores[q,col] = np.where(b[q],1-prob,prob) if col==2 else prob
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,prob=scores)
        print(tag,flush=True)


def run():
    from age_hazard_evidence_n29 import count
    from blind_neural_kernel_benchmark_d01 import allocation
    from conditional_spending_tabicl_n28 import raw13
    from five_scored_releases_d01 import load
    from locate_unresolved_after_pair_training_d01 import OUT as PREVIOUS
    from pool_aligned_spatial_and_weighted_models_d01 import OUT as ALIGNED
    from route_by_observed_berth_support_d01 import OUT as GEO
    ids,y,b,known,later,_,_ = load()
    n = len(y)
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,f.PassengerId)
    with np.load(PREVIOUS/'aligned.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        region = a['new']
    with np.load(ROOT/'artifacts/nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(ids,a['ids'])
        margin = a['conf']
    group = f.PassengerId.str[:4].to_numpy(str)
    OUT.mkdir(exist_ok=True)
    raw13(f.drop(columns=['Name','Transported'])).assign(Incumbent=b.astype(int),IncumbentMargin=margin).to_pickle(OUT/'features.pkl')
    np.savez_compressed(OUT/'reference.npz',ids=ids,y=y,parent=b,known=known,later=later,groups=group)
    witnesses = []
    for tag in TAGS:
        with np.load(ALIGNED/f'{tag}.npz') as a,np.load(GEO/f'{tag}.npz') as z:
            np.testing.assert_array_equal(ids,a['ids'])
            np.testing.assert_array_equal(ids,z['ids'])
            np.testing.assert_array_equal(a['fold'],z['fold'])
            plain,updated = a['plain'],a['candidate']
            witnesses.append(((updated>0)&(plain<=0)).any(1))
            np.savez_compressed(OUT/f'input_{tag}.npz',ids=ids,fold=a['fold'],inner=allocation(group,tag+'meta',2),
                                plain=plain,candidate=updated,support=z['support'])
    subprocess.run([str(ROOT/'.venv-tabpfn/bin/python'),__file__,'worker'],check=True)
    wrong = y!=b[:n]
    def stats(flag):
        return dict(all=count(flag[:n],known,wrong),later=count(flag[:n],later,wrong),
                    remaining=count(flag[:n],known&region[:n],wrong),test=int(flag[n:].sum()),
                    test_remaining=int((region[n:]&flag[n:]).sum()))
    banks = []
    parts = {}
    for tag,witness in zip(TAGS,witnesses,strict=True):
        with np.load(OUT/f'{tag}.npz') as a:
            np.testing.assert_array_equal(ids,a['ids'])
            p = a['prob']
        baseline,real,direct = (p>.5).T
        rules = dict(augmented=real,with_witness=real&witness,both_with_witness=real&direct&witness,
                     new=real&~baseline&witness, new_and_direct=real&~baseline&direct&witness)
        banks.append(rules)
        parts[tag] = dict(brier=np.square(p[:n][known]-wrong[known,None]).mean(0).tolist(),
                          actions={k:stats(m) for k,m in rules.items()})
    votes = {k:np.stack([p[k] for p in banks]).sum(0)>=2 for k in banks[0]}
    repeated = {k:stats(v) for k,v in votes.items()}
    REPORT.write_text(json.dumps(dict(partitions=parts,repeated=repeated,
           method='A frozen TabICLv2 gets labelled error examples from other early bookings in the same outer '
           'holdout as the request, so the component models are identical and exclude both sides. Compare plain '
           'model scores to changes from nearby bookings, position routing and difficulty weighting. Cross-check '
           'directly modeling transport against directly modeling incumbent mistakes. The historic incumbent and '
           'confidence proxy remain subject to earlier local model selection.'),indent=2)+'\n')
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,parent=b,region=region,**votes)
    print(repeated,flush=True)


if __name__=='__main__':
    if sys.argv[1:]==['worker']:
        predict()
    else:
        run()
