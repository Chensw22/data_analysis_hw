"""Add four label-free manifest position features to the scored ordinary TabICL expert."""
import argparse
import hashlib
import json
import os
import resource
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[key]="1"

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_row_representation_d03 import run as ref
from scored_context_incumbent import load_representation
from kaggle_workflow import sha256
from experiments.tabicl_position_d03.features import position_fields

ART=ROOT/"artifacts"
OUT=ART/"tabicl_position_d03"
REPORT=ROOT/"reports/tabicl_position_d03"
WEIGHT_HASH="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


def report_pair(y,parent,p):
    a,b=(parent>=.5)==y,(p>=.5)==y
    return dict(rows=len(y),before=int(a.sum()),after=int(b.sum()),fixed=int((~a&b).sum()),harmed=int((a&~b).sum()))


def run(tag):
    ids,pf=position_fields()
    x,y,groups,roster=ref.four.load_manifest()
    rid,ry,champ,known,late=load_representation()
    np.testing.assert_array_equal(ids,roster);np.testing.assert_array_equal(ids,rid)
    np.testing.assert_array_equal(y,ry);np.testing.assert_array_equal(groups,pf.BookingNumber)
    assert x.shape==(len(ids),15)
    for c in x.select_dtypes(include=["string","object"]).columns:
        x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    with np.load(ref.four.PREVIOUS/f"{tag}_ordinary.npz") as original,np.load(ref.four.OUT/f"{tag}_ordinary.npz") as scored:
        t,q=original["support"],original["ask"]
        np.testing.assert_array_equal(roster[t],original["support_ids"])
        np.testing.assert_array_equal(y[t],original["support_labels"])
        np.testing.assert_array_equal(q,scored["query"])
        np.testing.assert_array_equal(roster[q],original["query_ids"])
        assert sha256(ref.four.PREVIOUS/f"{tag}_ordinary.npz")==scored["source_hash"].item()
        assert scored["device"].item()=="cpu"
        ordinary=scored["p"]
    if tag=="full":
        np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    else:
        assert np.all(known[q]) and not np.intersect1d(groups[t],groups[q]).size
    assert len(t)==len(np.unique(t))==2048 and sha256(ref.four.WEIGHT)==WEIGHT_HASH
    xp=pd.concat([x,pf],axis=1)
    path=OUT/f"{tag}.npz"
    feature_hash=hashlib.sha256(np.ascontiguousarray(pf.to_numpy(np.float64)).tobytes()).hexdigest()
    if not path.exists():
        model=ref.estimator(4,False)
        model.fit(xp.iloc[t],y[t])
        np.testing.assert_array_equal(model.classes_,[0,1])
        # Independent queries in small chunks bound the size of attention tensors.
        outputs=[]
        for i in range(0,len(q),128):
            outputs.append(model.predict_proba(xp.iloc[q[i:i+128]])[:,1])
            print(f"{tag} {min(i+128,len(q))}/{len(q)} peak={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2:.0f}MiB",flush=True)
        pred=np.concatenate(outputs).astype(float)
        assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
        merged=ref.replay(champ[q],ordinary,pred,.5,1e-7)
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,ids=ids[q],query=q,support=t,support_ids=ids[t],support_labels=y[t],fields=xp.columns.to_numpy(str),
                            feature_hash=feature_hash,model_hash=WEIGHT_HASH,original=ordinary,expert=pred,parent=champ[q],prediction=merged)
        tmp.replace(path)
    with np.load(path) as z:
        assert z["feature_hash"].item()==feature_hash and z["model_hash"].item()==WEIGHT_HASH
        for key,expected in (("query",q),("support",t),("support_ids",ids[t]),("support_labels",y[t]),("original",ordinary),("parent",champ[q])):
            np.testing.assert_array_equal(z[key],expected)
        pred,merged=z["expert"],z["prediction"]
        np.testing.assert_array_equal(merged,ref.replay(champ[q],ordinary,pred,.5,1e-7))
    info=dict(rows=len(q),feature_hash=feature_hash,missing_counts=pf.isna().sum().to_dict())
    if tag!="full":
        info.update(ordinary_vs_augmented=report_pair(y[q],ordinary,pred),champion_vs_delta=report_pair(y[q],champ[q],merged))
    else:
        info["changed"]=int(((merged>=.5)!=(champ[q]>=.5)).sum())
    (REPORT/f"{tag}.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("tag",choices=["fold4","fold0","fold1","fold2","fold3","full"]);args=ap.parse_args()
    ref.four.torch.set_num_threads(1);ref.four.torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.tag)
