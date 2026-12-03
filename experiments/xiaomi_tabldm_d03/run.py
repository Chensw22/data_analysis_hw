"""Evaluate native Xiaomi-TabLDM probabilities on the existing booking-disjoint Causilo contexts."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
ART=ROOT/"artifacts/xiaomi_tabldm_d03"
REPORT=ROOT/"reports/xiaomi_tabldm_d03"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ART/"src"))
from tabldm import TabLDMClassifier
from experiments.lightpfn_d02.run import load_manifest,DESIGN
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import load_four_member

WEIGHT_SHA="7f8ec8b949c13e7187c0f11b189e03560eb28e02d286aa2cdad2d2a56b62bc9e"


def checkpoint():
    final=ART/"clf_default.ckpt"
    path=final if final.exists() else ART/"clf_default.ckpt.part"
    with path.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==WEIGHT_SHA
    if path!=final:
        path.rename(final)
    return final


def predict(x,y,t,q,weight,device,members=1):
    # One same-context, unaugmented probability ensemble member, matching the cached peer classifier.
    model=TabLDMClassifier(n_estimators=members,model_path=weight,allow_auto_download=False,device=device,
                          use_amp=False,enhance_candidates=False,kv_cache=True,random_state=441,
                          n_jobs=2,batch_size=1,use_fa3=False)
    start=time.monotonic()
    model.fit(x.iloc[t],y[t])
    fit=time.monotonic()-start
    p=np.concatenate([model.predict_proba(x.iloc[ch])[:,1] for ch in np.array_split(q,(len(q)+63)//64)])
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1)) and np.unique(p).size>1
    return p,dict(train=len(t),query=len(q),fit_seconds=fit,seconds=time.monotonic()-start,
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)


def run(part,device):
    torch.set_num_threads(2)
    weight=checkpoint()
    x,y,groups,ids=load_manifest()
    pids,py,champ,known,later=load_four_member()
    np.testing.assert_array_equal(ids,pids);np.testing.assert_array_equal(y,py)
    lookup=pd.Index(ids)
    for c in x.select_dtypes(exclude="number"):
        x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    assert x.shape[1]==15
    with np.load(DESIGN/"design.npz") as z:
        f=z["folds"][0,:len(y)]
        reserved=z["reserved"][:len(y)]
    k=4 if part=="probe" else int(part)
    q=np.flatnonzero(known & (f==k))
    with np.load(ART.parent/f"causilo_binary_regression_d02/fold{k}.npz") as z:
        t=lookup.get_indexer(z["support_ids"])
        cal=int(z["calibration"])
        np.testing.assert_array_equal(z["ids"][cal:],ids[q])
        baseline=z["raw"][cal:,0]
    assert len(t)==2048 and np.all(t>=0) and np.isin(t,np.flatnonzero((f!=k)&~reserved)).all()
    assert not np.intersect1d(groups[t],groups[q]).size
    if part=="probe":
        t=t[:256];q=q[:16]
    p,meta=predict(x,y,t,q,weight,device)
    print(part,meta,flush=True)
    REPORT.mkdir(exist_ok=True)
    out=REPORT/f"{part}.json"
    if part=="probe":
        out.write_text(json.dumps(dict(**meta,device=device,example_probabilities=p[:4].tolist()),indent=2)+"\n")
        return
    odds=lambda a:logit(np.clip(a,1e-7,1-1e-7))
    fitted=expit(odds(champ[q])+.5*(odds(p)-odds(baseline)))
    result=dict(**meta,reference=59260190,device=device,code_revision="90028eb0f2abb24c21a132abe73e42b957785362",
                weights_revision="d3d99bb87f698410ad489185bb3eccafbf48d7fe",weights_sha256=WEIGHT_SHA,
                mode="One member, FP32, cached support, 2048 identical support IDs to the matched Causilo model.",
                raw=comparison(y[q],baseline,p),half_replacement=comparison(y[q],champ[q],fitted))
    np.savez_compressed(ART/f"fold{k}.npz",train_ids=ids[t],ids=ids[q],native=p,matched=baseline,champion=champ[q],revised=fitted)
    out.write_text(json.dumps(result,indent=2)+"\n")
    print(result["raw"],result["half_replacement"],flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("part",choices=["probe","0","1","2","3","4"])
    ap.add_argument("--device",default="cpu",choices=["cpu","mps"])
    args=ap.parse_args()
    with threadpool_limits(2):
        run(args.part,args.device)
