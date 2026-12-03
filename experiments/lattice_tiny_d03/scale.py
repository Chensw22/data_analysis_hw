"""Compare standard and Tiny Lattice at equal settings; retain the prespecified size increment."""
import hashlib
import json
from time import monotonic

import numpy as np
from scipy.special import expit, logit
import torch
from threadpoolctl import threadpool_limits

from evaluate import (ROOT, OUT, REPORT, WEIGHTS, CHECKSUM, STANDARD_SHA, learner,
                      measure, load_manifest, load_four_member)

STANDARD = OUT/"standard_cls.ckpt"


def scores(x, y, ids, t, q, fold, standard):
    weights = STANDARD if standard else WEIGHTS
    digest = STANDARD_SHA if standard else CHECKSUM
    size = "default" if standard else "tiny"
    name = f"standard_{fold}" if standard else str(fold)
    path = OUT/f"{name}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["t"],t)
            np.testing.assert_array_equal(z["q"],q)
            np.testing.assert_array_equal(z["ids"],ids[q])
            assert z["sha256"].item()==digest
            return z["p"]
    with weights.open("rb") as stream:
        assert hashlib.file_digest(stream,"sha256").hexdigest()==digest
    start=monotonic()
    model=learner(weights,size)
    model.fit(x.iloc[t],y[t])
    np.testing.assert_array_equal(model.classes_,[0,1])
    # Match the Tiny evaluator's prediction batch layout.
    p=model.predict_proba(x.iloc[q])[:,1].astype(float)
    assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all() and np.ptp(p)>.01
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,t=t,q=q,ids=ids[q],p=p,sha256=digest,seconds=monotonic()-start)
    tmp.replace(path)
    return p


def run():
    torch.set_num_threads(2)
    x,y,g,ids=load_manifest()
    roster,labels,lp,known,later=load_four_member()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,labels)
    for col in x.select_dtypes(include=["string","object"]).columns:
        x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    n=len(y)
    parents=lp[:n]
    odds=lambda p:logit(p.clip(1e-7,1.-1e-7))
    values=np.full((n,4),np.nan)
    modes=("standard","tiny","quarter_standard","half_standard_minus_tiny")
    report=dict(reference="59260190",model_settings="All eligible training, two members, seed 441, CPU two threads.",
        formulas=["0.75*logit(parent)+0.25*logit(standard)","logit(parent)+0.5*(logit(standard)-logit(tiny))"],
        pilot_extension="Extend when either prespecified contrast has positive total net and nonnegative later net.",folds={})
    for k in (4,0,1,2,3):
        with np.load(ROOT/f"artifacts/dec02_three_action_repair_policy/reserved-raw-80971_{k}_references.npz") as z:
            t=z["train"];q=np.intersect1d(np.flatnonzero(known),z["query"])
            np.testing.assert_array_equal(ids,z["ids"])
            np.testing.assert_array_equal(y[t],z["y_train"])
        assert not np.intersect1d(g[t],g[q]).size
        std=scores(x,y,ids,t,q,f"fold{k}",True)
        tiny=scores(x,y,ids,t,q,f"fold{k}",False)
        values[q]=np.column_stack([std,tiny,expit(.75*odds(parents[q])+.25*odds(std)),
                                   expit(odds(parents[q])+.5*(odds(std)-odds(tiny)))])
        report["folds"][k]={m:measure(y[q],parents[q],values[q,j]) for j,m in enumerate(modes)}
        evaluated=np.isfinite(values[:,0])
        report["measured"]={region:{m:measure(y[mask],parents[mask],values[mask,j]) for j,m in enumerate(modes)}
            for region,mask in (("all",evaluated),("later",evaluated&later),("earlier",evaluated&~later)) if mask.any()}
        report["status"]="complete" if k==3 else "running"
        if k==0:
            passed=[]
            for m in modes[2:]:
                a=report["measured"]["all"][m]; l=report["measured"]["later"][m]
                if a["fixed"]>a["harmed"] and l["fixed"]>=l["harmed"]:
                    passed.append(m)
            report["pilot_passing_methods"]=passed
            if not passed:
                report["status"]="stopped_after_two_folds"
        np.savez_compressed(OUT/"scale_oof.npz",ids=ids[:n],known=known,later=later,evaluated=evaluated,
                            parent=parents,values=values,modes=modes)
        (REPORT/"scale_results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["folds"][k],report["status"],flush=True)
        if report["status"]=="stopped_after_two_folds":
            break


if __name__=="__main__":
    with threadpool_limits(2):
        run()
