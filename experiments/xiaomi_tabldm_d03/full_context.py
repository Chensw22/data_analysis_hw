"""Four classifier members using all eligible labeled context and the matched ordinary Causilo baseline."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.xiaomi_tabldm_d03.run import ART, REPORT, checkpoint, predict, load_four_member, load_manifest, DESIGN, comparison
from experiments.causilo_full_control_d03.run import load_test
from kaggle_workflow import validate_submission, sha256


def update(parent,new,old):
    odds=lambda a:logit(np.clip(a.astype(float),1e-7,1-1e-7))
    return expit(odds(parent)+.5*(odds(new)-odds(old)))


def run(k):
    ids,y,champ,known,later=load_four_member()
    x,labels,g,r=load_manifest()
    np.testing.assert_array_equal(ids,r);np.testing.assert_array_equal(y,labels)
    for c in x.select_dtypes(exclude="number"):
        x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    n=len(y)
    with np.load(DESIGN/"design.npz") as z:
        f=z["folds"][0,:n];r=z["reserved"][:n]
    if k=="test":
        q=np.arange(n,len(ids));t=np.arange(n)
        _,base,_=load_test(ids,n)
    else:
        k=int(k)
        t=np.flatnonzero(~r&(f!=k));q=np.flatnonzero(known&(f==k))
        with np.load(ART.parent/"causilo_full_d02"/f"fold{k}.npz") as cached:
            np.testing.assert_array_equal(cached["train"],t)
            idx=pd.Index(cached["ids"]).get_indexer(ids[q]);assert np.all(idx>=0)
            base=cached["p"][idx]
    assert not np.intersect1d(g[t],g[q]).size
    path=ART/f"full4_{k}.npz";out=REPORT/f"full4_{k}.json"
    if path.exists() and out.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"],ids[q]);np.testing.assert_array_equal(z["train_ids"],ids[t])
            np.testing.assert_array_equal(z["base"],base)
        return
    weight=checkpoint()
    p,meta=predict(x,y,t,q,weight,"cpu",members=4)
    revised=update(champ[q],p,base)
    np.savez_compressed(path,ids=ids[q],train_ids=ids[t],native=p,base=base,parent=champ[q],revised=revised)
    if k!="test":
        result=dict(runtime=meta,raw=comparison(y[q],base,p),half_replacement=comparison(y[q],champ[q],revised))
    else:
        result=dict(runtime=meta,test_changes=int(((revised>=.5)!=(champ[q]>=.5)).sum()))
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(k,result,flush=True)


if __name__=="__main__":
    torch.set_num_threads(2)
    with threadpool_limits(2):
        run(sys.argv[1])
