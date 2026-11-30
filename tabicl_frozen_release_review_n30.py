"""Use booking-disjoint in-context examples to compare predicting transport against predicting a release error."""
import argparse
import json
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parent
OUT=ROOT/'artifacts/nov30_tabicl_frozen_release_review'
REPORT=ROOT/'reports/nov23_matched_learning_curve/tabicl_frozen_release_review_n30.json'
TAGS=('random','ordered','30617')


def prepare():
    from conditional_spending_tabicl_n28 import raw13
    from learn_model_disputes_n30 import folds,inputs
    ids,y,_,_,conf,_,_,g,_=inputs();n=len(y)
    with np.load(ROOT/'artifacts/nov30_release_and_protocol_disagreement/aligned.npz') as z:
        np.testing.assert_array_equal(ids,z['ids']);np.testing.assert_array_equal(y,z['y']);b=z['reference']
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    raw=raw13(f.drop(columns=['Name','Transported']))
    raw['IncumbentTransported']=b.astype(int)
    raw['IncumbentMargin']=conf
    OUT.mkdir(exist_ok=True)
    raw.to_pickle(OUT/'passengers.pkl')
    for tag in TAGS:
        for k,(q,s) in enumerate(folds(tag,ids,y,g)):
            local=q[q<n];ln=len(local)
            half=np.array([zlib.crc32((tag+'-review-'+v).encode())%2 for v in g[q]])
            for j in (0,1):
                bank=np.flatnonzero(half[:ln]!=j);ask=np.flatnonzero(half==j)
                assert not np.isin(g[q[bank]],g[q[ask]]).any()
                rows=np.r_[q[bank],q[ask]]
                np.savez_compressed(OUT/f'input_{tag}_{k}_{j}.npz',indices=rows,scores=s[np.r_[bank,ask]],
                              y=y[q[bank]],original=b[rows],ids=ids[rows])


def predict():
    import hashlib
    import torch
    from tabicl_routed_context_n23 import WEIGHT,DIGEST,TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest()==DIGEST
    torch.set_num_threads(2)
    raw=pd.read_pickle(OUT/'passengers.pkl')
    for tag in TAGS:
        for k in range(8):
            for j in (0,1):
                with np.load(OUT/f'input_{tag}_{k}_{j}.npz') as z:
                    ix=z['indices'];scores=z['scores'];y=z['y'];b=z['original'];ids=z['ids']
                l=len(y);p=OUT/f'pred_{tag}_{k}_{j}.npz'
                if p.exists():
                    with np.load(p) as z:
                        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['labels'],y)
                    continue
                aug=pd.DataFrame(scores,columns=['Transformer','Boost','Interaction','Receipt','FieldTree','CabinRegion'])
                features=pd.concat([raw.iloc[ix].reset_index(drop=True),aug],axis=1)
                predictions=[]
                for target in (y,b[:l]!=y):
                    model=TabICLClassifier(n_estimators=2,model_path=WEIGHT,allow_auto_download=False,device='cpu',
                                batch_size=1,n_jobs=2,random_state=39911+k,kv_cache=False,use_amp=False,use_fa3=False)
                    model.fit(features.iloc[:l],target)
                    predictions.append(model.predict_proba(features.iloc[l:])[:,1])
                np.savez_compressed(p,ids=ids,labels=y,scores=np.column_stack(predictions))
            print(tag,k,flush=True)


def report():
    from age_hazard_evidence_n29 import count
    from export_mixed_service_identity_evidence_n30 import paired_order_uncertainty
    with np.load(ROOT/'artifacts/nov30_release_and_protocol_disagreement/aligned.npz') as z:
        ids=z['ids'];y=z['y'];b=z['reference'];known=z['known'];later=z['later']
        district=z['other_common'];quiet=z['historical_quiet'];dispute=z['release_disagreement']
    with np.load(ROOT/'artifacts/nov30_remaining_error_sources/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);hard=z['still_unrecovered']
    n=len(y);index=pd.Index(ids);g=np.array([v[:4] for v in ids[:n]])
    plans={};score_report={};raw=[]
    for tag in TAGS:
        pa=np.full((len(ids),2),np.nan)
        for k in range(8):
            for j in (0,1):
                with np.load(OUT/f'pred_{tag}_{k}_{j}.npz') as z:
                    q=index.get_indexer(z['ids'][len(z['labels']):])
                    assert (q>=0).all() and np.isnan(pa[q]).all()
                    pa[q]=z['scores']
        assert np.isfinite(pa).all()
        raw.append(pa)
        direct=np.where(b,1-pa[:,0],pa[:,0]);error=pa[:,1]
        plans[tag]=dict(direct=direct>.5,error=error>.5,both=(error>.5)&(direct>.5),
                        pooled=direct+error>1,distinct_error=(error>.5)&(direct<=.5))
        score_report[tag]=dict(direct=float(np.mean((pa[:n,0]>=.5)==y)),error=float(np.mean((b[:n]^(error[:n]>.5))==y)))
    banks=list(plans.values())
    plans['majority']={k:np.stack([r[k] for r in banks]).sum(0)>=2 for k in banks[0]}
    def stats(v,m):
        f=v&m;wrong=y!=b[:n]
        return dict(all=count(f[:n],known,wrong),later=count(f[:n],later,wrong),test=int(f[n:].sum()))
    areas=dict(all=np.ones(len(ids),bool),district=district,quiet=quiet,last435=hard,real_file_disputes=dispute)
    result={tag:{k:{s:stats(v,m) for s,m in areas.items()} for k,v in rules.items()} for tag,rules in plans.items()}
    result['majority_order_interval']={k:paired_order_uncertainty(g,known,v[:n],y!=b[:n]) for k,v in plans['majority'].items()}
    result.update(accuracy=score_report,method='For each original held-out fold split bookings in half. Labelled in-context '
                  'examples and queries have no booking overlap. Both see raw passenger fields, six matched-fold predictions, '
                  'the scored incumbent decision and its proxy margin. Two frozen transformers predict transport or error with '
                  'identical context and features. This is retrospective evaluation of the historical reference.')
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,probabilities=np.stack(raw))
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(score_report,{k:(v['all'],v['district']) for k,v in result['majority'].items()},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['prepare','predict','report'])
    {'prepare':prepare,'predict':predict,'report':report}[p.parse_args().stage]()
