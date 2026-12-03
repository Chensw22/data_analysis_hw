"""Benchmark the original RealMLP-TD classifier prescription from the standalone upstream wheel."""
from dataclasses import asdict
from pathlib import Path
import gc
import hashlib
import json
import resource
import sys
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.model_selection import GroupShuffleSplit
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.lightpfn_d02.run import DESIGN,load_manifest
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import load_four_member

OUT=ROOT/"artifacts/realmlp_td_d03"
REPORT=ROOT/"reports/realmlp_td_d03"
WHEEL=OUT/"pytabkit-1.8.0-py3-none-any.whl"
DIGEST="11637959137946de1447e18192c81aae903262b25c3ed49524eaf61d1ef98e9e"
CATS=["HomePlanet","CryoSleep","Destination","VIP","Deck","Side"]


def upstream():
    assert hashlib.sha256(WHEEL.read_bytes()).hexdigest()==DIGEST
    folder=OUT/"standalone"/"realmlp"
    folder.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(WHEEL) as wheel:
        for name in ("__init__.py","model.py","train.py"):
            blob=wheel.read("pytabkit/models/realmlp/"+name)
            p=folder/name
            if not p.exists():
                p.write_bytes(blob)
            assert p.read_bytes()==blob
    sys.path.insert(0,str(folder.parent))
    from realmlp import RealMLPConfig,fit,predict
    return RealMLPConfig.td_class(),fit,predict


def encode(frame,fit_ids):
    nums=frame.drop(columns=CATS).to_numpy(dtype=np.float32,na_value=np.nan)
    levels=[sorted(frame[c].iloc[fit_ids].dropna().unique().tolist()) for c in CATS]
    categories=np.column_stack([pd.Categorical(frame[c],categories=ls).codes.astype(np.int64)+1
                                for c,ls in zip(CATS,levels,strict=True)])
    return torch.from_numpy(nums),torch.from_numpy(categories),[1+len(v) for v in levels]


def peak_mib():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/(1024**2)


def fit_split(cfg,fit,predict,x,y,groups,ids,train,ask,k):
    f=OUT/f"fold{k}.npz"
    inner,val=next(GroupShuffleSplit(n_splits=1,test_size=.2,random_state=441).split(train,groups=groups[train]))
    assert not np.intersect1d(groups[train[inner]],groups[train[val]]).size
    assert not np.intersect1d(groups[train],groups[ask]).size
    if not f.is_file():
        start=time.monotonic()
        train_frame=x.iloc[train].reset_index(drop=True)
        xt,ct,card=encode(train_frame,inner)
        target=torch.from_numpy(y[train].astype(np.int64)).reshape(-1,1)
        t,v=[torch.from_numpy(ix).reshape(1,-1) for ix in (inner,val)]
        model,info=fit(cfg,xt,ct,card,target,t,val_idxs=v,n_classes=2,seed=441,device="cpu")
        best=info["best_mean_epochs"]
        assert len(best)==1 and 1<=best[0]<=cfg.n_epochs
        print(f"Fold {k}, inner epoch {best[0]}/{cfg.n_epochs}, RSS {peak_mib():.0f} MiB",flush=True)
        del model,xt,ct
        gc.collect()
        # Map both sets using vocabulary from the outer training pool, supply only training labels to fit.
        combined=x.iloc[np.r_[train,ask]].reset_index(drop=True)
        local=np.arange(len(train))
        xt,ct,card=encode(combined,local)
        fitted,_=fit(cfg,xt[:len(train)],ct[:len(train)],card,target,torch.from_numpy(local[None,:]),
                     stop_epochs=best,n_classes=2,seed=441,device="cpu")
        with torch.no_grad():
            logits=predict(fitted,xt[len(train):],ct[len(train):])[0]
            p=logits.softmax(-1)[:,1].numpy().copy()
            probe=np.linspace(0,len(ask)-1,17,dtype=int)
            alt=predict(fitted,xt[len(train):][probe],ct[len(train):][probe])[0].softmax(-1)[:,1].numpy()
        np.testing.assert_allclose(p[probe],alt,atol=5e-6,rtol=0)
        assert np.isfinite(p).all()
        np.savez_compressed(f,train=train,ask=ask,ids=ids[ask],inner=train[inner],val=train[val],p=p,
                            epoch=best[0],peak_rss_mib=peak_mib(),seconds=time.monotonic()-start,wheel_sha256=DIGEST)
    with np.load(f) as z:
        for key,arr in (("train",train),("ask",ask),("ids",ids[ask]),("inner",train[inner]),("val",train[val])):
            np.testing.assert_array_equal(z[key],arr)
        assert z["wheel_sha256"].item()==DIGEST
        return z["p"],dict(chosen_epoch=int(z["epoch"]),peak_rss_mib=float(z["peak_rss_mib"]),
                           seconds=float(z["seconds"]),inner_rows=len(inner),validation_rows=len(val),refit_rows=len(train))


def main():
    cfg,fit,predict=upstream()
    assert cfg.n_epochs==256 and cfg.val_metric_name=="class_error" and cfg.use_ls and cfg.n_ens==1
    x,y,groups,ids=load_manifest()
    assert x.shape==(12970,15)
    rid,truth,parent,known,late=load_four_member()
    np.testing.assert_array_equal(rid,ids)
    np.testing.assert_array_equal(y,truth)
    n=len(y)
    with np.load(DESIGN/"design.npz") as z:
        fold,reserved=z["folds"][0,:n],z["reserved"][:n]
    with np.load(ROOT/"artifacts/causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        anchor=z["causilo_full"][:n]
    with np.load(ROOT/"artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        legacy=z["parent"][:n]
    p=np.full(n,np.nan)
    odds=lambda v:logit(np.clip(np.asarray(v,dtype=float),1e-7,1.-1e-7))
    def metrics(rows):
        # Full-context component is in the champion at weight 1. Substitute half its log-odds.
        # The original signed log(2) vote and the regional retrieval adjustment remain intact.
        vote=np.where(legacy[rows],np.log(2.),-np.log(2.))
        cluster_component=odds(parent[rows])-(odds(anchor[rows])+vote)
        h=expit(odds(parent[rows])+.5*(odds(p[rows])-odds(anchor[rows])))
        explicit=expit(.5*odds(p[rows])+.5*odds(anchor[rows])+vote+cluster_component)
        np.testing.assert_allclose(explicit,h,atol=2e-15,rtol=0)
        return dict(raw_vs_full_causilo=comparison(y[rows],anchor[rows],p[rows]),
                    half_replacement_vs_59260190=comparison(y[rows],parent[rows],h))
    report=dict(reference=59260190,release="pytabkit 1.8.0",wheel_sha256=DIGEST,config=asdict(cfg),
                implementation="Unmodified standalone realmlp/model.py and train.py from the PyPI wheel; "
                               "no iLTM preprocessing or pretrained weights. Native categorical/numerical preprocessing.",
                design="Seed 441, CPU single-thread. Per outer fold choose epoch on a 20% booking-disjoint "
                       "validation set; refit using all outer training rows. Upper bound 256 epochs per published td_class. "
                       "Evaluate raw predictions and half replacement leaving the signed 2:1 old vote and regional contrast unchanged.",
                folds={})
    for k in (4,0,1,2,3):
        if k==1:
            A=report["pooled"]["half_replacement_vs_59260190"]["net"]
            B=report["folds"]["4"]["half_replacement_vs_59260190"]["net"]
            if A<=0 or B<0:
                break
        train=np.flatnonzero((fold!=k)&~reserved)
        ask=np.flatnonzero((fold==k)&known)
        assert k!=4 or np.array_equal(ask,np.flatnonzero(late))
        with np.load(ROOT/f"artifacts/causilo_full_d02/fold{k}.npz") as z:
            np.testing.assert_array_equal(z["train"],train)
        p[ask],checks=fit_split(cfg,fit,predict,x,y,groups,ids,train,ask,k)
        report["folds"][str(k)]=dict(**checks,**metrics(ask))
        report["pooled"]=metrics(np.flatnonzero(np.isfinite(p)))
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print("fold",k,report["folds"][str(k)],flush=True)


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        main()
