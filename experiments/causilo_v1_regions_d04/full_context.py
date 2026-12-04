"""Contrast local and full-population effects within each generation of Causilo."""
import fcntl
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison, load_test, load_validation
from experiments.causilo_regional_background_d04.run import freeze
from experiments.causilo_v1_regions_d04 import run as regional
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region


def fit(tag):
    import torch
    from experiments.lightpfn_d02.run import load_manifest
    sys.path.insert(0,str(ART/"causilo_d02/packages"))
    from causilo import CausiloClassifier
    torch.set_num_threads(2)
    x,y,group,ids=load_manifest()
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        fold,held=z["folds"][0,:len(y)],z["reserved"][:len(y)]
        if tag=="full":
            train,q=np.arange(len(y)),np.arange(len(y),len(ids))
        else:
            k=int(tag[4:])
            train=np.flatnonzero((fold!=k)&~held)
            _,_,_,mask,_=load_crossed_region()
            q=np.flatnonzero(mask&(fold==k))
    assert not np.isin(group[q],group[train]).any()
    model=CausiloClassifier(model_version="1.0", checkpoint_path=regional.WEIGHT,
                            n_estimators=4,random_state=441,device="cpu",use_kv_cache=True)
    model.fit(x.iloc[train],y[train])
    p=np.concatenate([model.predict_proba(x.iloc[q[i:i+64]])[:,1] for i in range(0,len(q),64)]).astype(float)
    assert np.isfinite(p).all()
    path=regional.OUT/f"{tag}_all_bookings.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,ids=ids[q],q=q,support=ids[train],p=p,weight_sha256=regional.DIGEST)
    tmp.replace(path)


def main():
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    _,full,_,fold=load_validation(ids,y,known)
    _,test_full,_=load_test(ids,n)
    oof=np.full((n,4),np.nan)
    report=dict(reference=59326492,method="Fit each release with four members on every eligible training booking. The regional specialist uses eight members on the same 2048 passengers in both releases. Compare the local-minus-full-population log-odds difference between releases. Apply a quarter of this difference to the champion. A diagnostic replaces the full-context 1.5 probability by an equal 1.0/1.5 arithmetic mean.",gate="At two folds and at five, require positive accuracy gain with the real local-minus-population contrast and a better log loss than the champion. Evaluate the global blend as a separate diagnostic.",folds={})
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known&(fold==k))
        global15=test_full if k=="full" else full[q]
        path=regional.OUT/f"{tag}_all_bookings.npz"
        with (ART/"causilo_regional_fit.lock").open("a") as slot:
            fcntl.flock(slot,fcntl.LOCK_EX)
            if not path.exists():
                if not regional.WEIGHT.exists():
                    regional.fetch()
                subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",__file__,tag],check=True)
            if any(not (regional.OUT/f"{tag}_{i}.npz").exists() for i in range(6)):
                subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",regional.__file__,tag],check=True)
        with np.load(path) as z:
            np.testing.assert_array_equal(ids[q],z["ids"])
            assert z["weight_sha256"].item()==regional.DIGEST
            global1=z["p"]
        local15,local1=(np.full(len(q),np.nan) for _ in range(2))
        for c in range(6):
            s,r,qids,old,source_sha=regional.sources(tag,c)
            ix=np.searchsorted(q,r)
            np.testing.assert_array_equal(q[ix],r)
            with np.load(regional.OUT/f"{tag}_{c}.npz") as z:
                np.testing.assert_array_equal(z["ids"],qids)
                np.testing.assert_array_equal(z["support"],ids[s])
                assert z["source_sha256"].item()==source_sha
                local1[ix],local15[ix]=z["p"],old
        assert np.isfinite(local1).all() and np.isfinite(local15).all()
        lg1,lg15,ll1,ll15=(logit(np.clip(p,1e-7,1-1e-7)) for p in (global1,global15,local1,local15))
        delta=(ll1-lg1)-(ll15-lg15)
        a=np.full(len(q),.5)
        b=expit(delta/2)
        updated=replay(champ[q],a,b,.5,1e-7)
        diag=replay(champ[q],global15,(global1+global15)/2,1.,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((updated>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],a,b,updated,report,version="rank_first_causilo_dual_release_context_contrast")
            return
        oof[q]=np.column_stack([global1,global15,updated,diag])
        obs=np.isfinite(oof[:,2])
        report["folds"][k]=dict(contrast=comparison(y[q],champ[q],updated),global_blend=comparison(y[q],champ[q],diag))
        report["all"]=comparison(y[obs],champ[:n][obs],oof[obs,2])
        report["later"]=comparison(y[late],champ[:n][late],oof[late,2])
        report["global_blend"]=comparison(y[obs],champ[:n][obs],oof[obs,3])
        report["v1_vs_v15_global"]=comparison(y[obs],oof[obs,1],oof[obs,0])
        a=report["all"]
        stop=k in (0,3) and (a["net"]<=0 or a["after_log_loss"]>=a["before_log_loss"])
        if k==3:
            np.testing.assert_array_equal(known,obs)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (regional.REPORT/"full_context.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,a["net"],report["global_blend"]["net"],report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    with threadpool_limits(2):
        if len(sys.argv)==2:
            fit(sys.argv[1])
        else:
            main()
