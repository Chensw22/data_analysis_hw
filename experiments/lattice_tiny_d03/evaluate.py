"""Evaluate the pinned Lattice Tiny model on held bookings using official passenger fields."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from time import monotonic

os.environ["HF_HUB_OFFLINE"]="1"
import numpy as np
from scipy.special import expit,logit
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"artifacts/lattice_tiny_d03"
REPORT=ROOT/"reports/lattice_tiny_d03"
WEIGHTS=OUT/"cls.ckpt"
CHECKSUM="bcc6c0a3b397111ad5b9f2bfa18666f4ca41affadf07757e5d5f1e4c3489d091"
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(OUT/"Lattice-1.0.0/src"))
from lattice import LatticeClassifier
from experiments.lightpfn_d02.run import load_manifest
from scored_context_incumbent import load_four_member


STANDARD_SHA="f9a08e55e7b17a216ed11c22d2f684fc2d26a4abe0040c68862a1d52f6eb80fb"


def learner(path=WEIGHTS,size="tiny"):
    return LatticeClassifier(model_size=size,model_path=path,device="cpu",n_estimators=2,
        batch_size=1,random_state=441,n_jobs=2,kv_cache=False,use_amp=False,use_fa3=False)


def measure(target,parent,prob):
    before=(parent>=.5)==target
    after=(prob>=.5)==target
    return dict(rows=len(target),parent_correct=int(before.sum()),correct=int(after.sum()),
                fixed=int((after&~before).sum()),harmed=int((before&~after).sum()))


def run(smoke):
    torch.set_num_threads(2)
    x,y,g,ids=load_manifest()
    roster,labels,lp,known,later=load_four_member()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(labels,y)
    assert x.shape==(12970,15)
    for col in x.select_dtypes(include=["string","object"]).columns:
        x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    result={"reference":"59260190","features":list(x.columns),"model":"Lattice Tiny v1.0.1; code v1.0.0",
        "sha256":CHECKSUM,"weight_commit":"c0ea3161d222fca03ef5474e365083995aeeceaa","folds":{},
        "protocol":"Two native members, CPU, fixed seed 441. Use all eligible training bookings. Primary is a quarter Lattice log-odds with 3/4 incumbent log-odds. Five folds if primary improves both pilot folds; raw and equal-log-odds are diagnostics."}
    n=len(y); overlay=lambda base,p,w: expit((1-w)*logit(base.clip(1e-7,1.-1e-7))+w*logit(p.clip(1e-7,1.-1e-7)))
    scored=np.full(n,np.nan)
    for k in (4,0,1,2,3):
        with np.load(ROOT/f"artifacts/dec02_three_action_repair_policy/reserved-raw-80971_{k}_references.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids)
            t=z["train"];q=np.intersect1d(np.flatnonzero(known),z["query"])
            np.testing.assert_array_equal(y[t],z["y_train"])
        assert not np.intersect1d(g[t],g[q]).size
        if smoke:
            t=t[:192];q=q[:32]
        path=OUT/("smoke.npz" if smoke else f"fold{k}.npz")
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z["t"],t)
                np.testing.assert_array_equal(z["q"],q)
                np.testing.assert_array_equal(z["ids"],ids[q])
                assert z["sha256"].item()==CHECKSUM
                p=z["p"]
        else:
            with WEIGHTS.open("rb") as stream:
                assert hashlib.file_digest(stream,"sha256").hexdigest()==CHECKSUM
            start=monotonic(); model=learner()
            model.fit(x.iloc[t],y[t])
            np.testing.assert_array_equal(model.classes_,[0,1])
            p=model.predict_proba(x.iloc[q])[:,1].astype(float)
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.ptp(p)>.01
            tmp=path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp,t=t,q=q,ids=ids[q],p=p,seconds=monotonic()-start,sha256=CHECKSUM)
            tmp.replace(path)
        print("Lattice",k,len(t),len(q),"finished",flush=True)
        if smoke:
            return
        scored[q]=p
        result["folds"][k]={"eligible_training":len(t),
            "direct":measure(y[q],lp[q],p),"quarter":measure(y[q],lp[q],overlay(lp[q],p,.25)),
            "half":measure(y[q],lp[q],overlay(lp[q],p,.5))}
        valid=np.isfinite(scored)
        result["measured"]={name:{mode:measure(y[mask],lp[:n][mask],prob[mask]) for mode,prob in
            (("direct",scored),("quarter",overlay(lp[:n],scored,.25)),("half",overlay(lp[:n],scored,.5)))}
            for name,mask in (("all",valid),("later",valid&later),("early",valid&~later)) if mask.any()}
        result["status"]="complete" if k==3 else "running"
        if k==0 and any(z["quarter"]["fixed"]<=z["quarter"]["harmed"] for z in result["folds"].values()):
            result["status"]="stopped_after_two_folds"
        (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        print(result["folds"][k],flush=True)
        if result["status"]=="stopped_after_two_folds":
            break


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--smoke",action="store_true")
    with threadpool_limits(2):
        run(parser.parse_args().smoke)
