"""Evaluate the native 16-view Causilo plan on the six scored regional contexts."""
from dataclasses import replace
import fcntl
import json
from pathlib import Path
import resource
import subprocess
import sys
from unittest.mock import patch

import numpy as np
from scipy.special import softmax
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.causilo_v1_regions_d04.run import sources
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART,load_crossed_region

NAME="causilo_sixteen_regions_d04"
OUT,REPORT=ART/NAME,ROOT/"reports"/NAME


def predict(x,y,s,q,count,block,plain=False):
    from causilo import CausiloClassifier
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    from contextlib import nullcontext
    model=CausiloClassifier(checkpoint_path=ART/"causilo_d02/model.safetensors",device="cpu",
                            n_estimators=count,random_state=441,max_context=2048,use_kv_cache=True)
    logits,views,signs,permutations=[],[],[],[]
    for start in range(0,count,block):
        selected=slice(start,start+block)
        def subset(**args):
            assert args["n_estimators"]==count
            plan=make_ensemble_plan(**args)
            return replace(plan,feature_signs=plan.feature_signs[selected], feature_views=plan.feature_views[selected],
                           class_permutations=plan.class_permutations[selected])
        hook=nullcontext() if plain else patch("causilo.v1_5.data.ensemble.make_ensemble_plan",subset)
        with hook:
            model.fit(x.iloc[s],y[s])
        plan=model._engine.state.dataset.ensemble
        assert len(plan.feature_views)==min(block,count-start)
        views.extend(plan.feature_views)
        signs.extend(plan.feature_signs)
        permutations.extend(plan.class_permutations)
        logits.append(np.vstack([model.predict_logits(x.iloc[q[i:i+64]]) for i in range(0,len(q),64)]))
    together=np.mean(np.stack(logits).astype(np.float64),axis=0)
    return softmax(together,axis=1)[:,1],np.asarray(logits),np.array(views),np.array(signs),np.array(permutations)


def fit(tag,c):
    import torch
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    sys.path.insert(0,str(ART/"causilo_d02/packages"))
    from experiments.lightpfn_d02.run import load_manifest
    x,y,group,ids=load_manifest()
    s,q,qids,baseline,ref=sources(tag,c)
    np.testing.assert_array_equal(ids[q],qids)
    assert len(np.unique(s))==2048 and not np.isin(group[q],group[s]).any() and s.max()<len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as d:
        np.testing.assert_array_equal(d["ids"],ids)
        if tag!="full":
            k=int(tag[4:])
            assert (~d["reserved"][s]).all() and (d["folds"][0,s]!=k).all() and (d["folds"][0,q]==k).all()
    with patch("causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE",2):
        if not (REPORT/"batch_check.json").exists():
            # Verify independent plan slicing and float64 logit reduction against the
            # unmodified native ensemble, then against a scored 2048-support run.
            small,probe=s[::16],q[:8]
            base=predict(x,y,small,probe,16,16,True)
            sliced=predict(x,y,small,probe,16,2)
            for a,b in zip(base[2:],sliced[2:]):
                np.testing.assert_array_equal(a,b)
            np.testing.assert_allclose(base[0],sliced[0],rtol=0,atol=5e-6)
            recovered=predict(x,y,s,q[:8],8,2)[0]
            np.testing.assert_allclose(recovered,baseline[:8],rtol=0,atol=5e-6)
            check=dict(full_sixteen_max_difference=float(np.max(abs(base[0]-sliced[0]))),
                       official_eight_max_difference=float(np.max(abs(recovered-baseline[:8]))),
                       views=base[2].tolist(), member_batch=2)
            (REPORT/"batch_check.json").write_text(json.dumps(check,indent=2)+"\n")
        if len(q):
            p,logits,views,signs,classes=predict(x,y,s,q,16,2)
            assert np.array_equal(np.bincount(views),[8,4,4])
        else:
            p,logits,views,signs,classes=np.empty(0),np.empty((8,0,2)),[],[],[]
    path=OUT/f"{tag}_{c}.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,ids=ids[q],support=ids[s],labels=y[s],q=q,p=p,
                        pair_logits=logits,views=views,signs=signs,classes=classes,source_sha256=ref,
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    tmp.replace(path)
    print(tag,c,len(q),flush=True)


def main():
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as d:
        fold=d["folds"][0,:n]
    oof=np.full((n,4),np.nan)
    report=dict(reference=59326492,method="Replace the eight native Causilo 1.5 regional views with sixteen at seed 441. Each region uses the original 2048 support and original query routing. The sixteen views have eight base, four robust and four alternative preprocessing slots. Reconstruct author ensemble logits in batches of two and keep the ordinary and TabICL components fixed.",gate="After the first two folds require a positive native or transferred pooled gain. Before test export require positive pooled five-fold transferred accuracy and either a nonnegative late fold or positive accuracy in three folds.",folds={})
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known&(fold==k))
        old,new=(np.full(len(q),np.nan) for _ in range(2))
        for c in range(6):
            path=OUT/f"{tag}_{c}.npz"
            if not path.exists():
                with (ART/"causilo_regional_fit.lock").open("a") as lock:
                    fcntl.flock(lock,fcntl.LOCK_EX)
                    subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",__file__,tag,str(c)],check=True)
            s,rows,qids,native,ref=sources(tag,c)
            ix=np.searchsorted(q,rows)
            np.testing.assert_array_equal(q[ix],rows)
            assert np.isnan(new[ix]).all()
            with np.load(path) as z:
                for key,v in (("ids",qids),("support",ids[s]),("labels",y[s]),("q",rows)):
                    np.testing.assert_array_equal(z[key],v)
                assert z["source_sha256"].item()==ref
                p=softmax(z["pair_logits"].astype(float).mean(axis=0),axis=1)[:,1]
                np.testing.assert_array_equal(p,z["p"])
                old[ix],new[ix]=native,p
        assert np.isfinite(new).all() and np.isfinite(old).all()
        result=replay(champ[q],old,new,.5,1e-7)
        average=replay(champ[q],old,(old+new)/2,.5,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(np.sum((result>=.5)!=(champ[q]>=.5)))
            freeze(ids[q],champ[q],old,new,result,report,version="rank_first_causilo_sixteen_regions")
            return
        oof[q]=np.column_stack([old,new,result,average])
        obs=np.isfinite(oof[:,2])
        report["folds"][k]=dict(native=comparison(y[q],old,new),delta=comparison(y[q],champ[q],result))
        report["native"]=comparison(y[obs],oof[obs,0],oof[obs,1])
        report["all"]=comparison(y[obs],champ[:n][obs],oof[obs,2])
        report["diagnostic_average"]=comparison(y[obs],champ[:n][obs],oof[obs,3])
        report["later"]=comparison(y[late],champ[:n][late],oof[late,2])
        stop=k==0 and max(report[v]["net"] for v in ("native","all"))<=0
        if k==3:
            np.testing.assert_array_equal(obs,known)
            stop=report["all"]["net"]<=0 or (report["later"]["net"]<0 and
                                             sum(f["delta"]["net"]>0 for f in report["folds"].values())<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,report["native"]["net"],report["all"]["net"],report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(2):
        if len(sys.argv)==3:
            fit(sys.argv[1],int(sys.argv[2]))
        else:
            main()
