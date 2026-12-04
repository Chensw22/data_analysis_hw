"""Give matched TabICL models an honest tree risk and change only their target."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

NAME = "tabicl_teacher_errors_d04"
OUT = ART/NAME
REPORT = ROOT/"reports"/NAME
VERSION = "rank_first_teacher_error_tabicl"


def worker(tag):
    import gc
    import torch
    from sklearn.model_selection import GroupKFold
    from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
    from experiments.tababax_probe_d03.run import read_rows
    from experiments.tabicl_row_representation_d03.run import estimator
    torch.set_num_threads(1)
    k = "full" if tag=="full" else int(tag)
    x,y,ids,s,q = read_rows(k)
    n = len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        group=z["group"]
        train=np.arange(n) if tag=="full" else np.flatnonzero(~z["reserved"][:n] & (z["folds"][0,:n]!=k))
    assert np.isin(s,train).all() and not np.intersect1d(group[train],group[q]).size
    cat=x.copy()
    for col in CATEGORIES:
        cat[col]=cat[col].fillna("__MISSING__").astype(str)
    inner=GroupKFold(n_splits=3,shuffle=True,random_state=441)
    risk=np.full(len(ids),np.nan)
    query_views=[]
    for grow,held in inner.split(train,groups=group[train]):
        a,b=train[grow],train[held]
        assert not np.intersect1d(group[a],group[b]).size
        model=fit(cat,y,a)
        risk[b]=model.predict_proba(cat.iloc[b])[:,1]
        query_views.append(model.predict_proba(cat.iloc[q])[:,1])
    risk[q]=np.mean(query_views,axis=0)
    prior_tag=tag if tag=="full" else f"fold{tag}"
    with np.load(ART/"tabicl_support_prevalence_d04"/f"{prior_tag}_teacher.npz") as archived:
        np.testing.assert_array_equal(archived["support"],ids[train])
        np.testing.assert_allclose(archived["scores"],risk[train],rtol=0,atol=1e-10)
    x["TreeProbability"]=risk
    flag=risk>=.5
    out={}
    for mode,target in (("direct",y[s]),("mistake",(flag[s]!=y[s]).astype(int))):
        learner=estimator(4,False)
        learner.fit(x.iloc[s],target)
        p=learner.predict_proba(x.iloc[q])[:,1].astype(float)
        out[mode]=p
        del learner
        gc.collect()
    reconstructed=np.where(flag[q],1-out["mistake"],out["mistake"])
    assert np.isfinite(reconstructed).all()
    path=OUT/f"{tag}.npz"
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,ids=ids[q],q=q,support=ids[s],support_risk=risk[s],y=y[s],
                        teacher_views=query_views,teacher=risk[q],reconstructed=reconstructed,**out)
    temp.replace(path)


def main():
    ids,y,base,known,late=load_crossed_region()
    n=len(y)
    direct,corrected,transferred=(np.full(n,np.nan) for _ in range(3))
    report=dict(reference=59326492,folds={},method="Add one held-booking CatBoost transport probability "
                "as a feature to four-view TabICL on the frozen ordinary support. One fit predicts the "
                "passenger label, the other predicts whether the tree's hard decision is wrong. Decode "
                "the error probability to transport probability and use half the log odds contrast. "
                "For query passengers the risk is the mean from the three inner teachers.")
    for k in (4,0,1,2,3,"full"):
        tag=str(k)
        path=OUT/f"{tag}.npz"
        if not path.exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",__file__,tag],check=True)
        with np.load(path) as z:
            q,a,b=z["q"],z["direct"],z["reconstructed"]
            np.testing.assert_array_equal(z["ids"],ids[q])
            np.testing.assert_array_equal(b,np.where(z["teacher"]>=.5,1-z["mistake"],z["mistake"]))
        p=replay(base[q],a,b,.5,1e-7)
        if k=="full":
            np.testing.assert_array_equal(q,np.arange(n,len(ids)))
            report["changed_vs_59326492"]=int(((p>=.5)!=(base[q]>=.5)).sum())
            freeze(ids[q],base[q],a,b,p,report,version=VERSION)
            return
        direct[q],corrected[q],transferred[q]=a,b,p
        obs=np.isfinite(transferred)
        report["folds"][k]=dict(native=comparison(y[q],a,b),delta=comparison(y[q],base[q],p))
        report["native"]=comparison(y[obs],direct[obs],corrected[obs])
        report["all"]=comparison(y[obs],base[:n][obs],transferred[obs])
        report["later"]=comparison(y[late],base[:n][late],transferred[late])
        stop=k==0 and max(report["native"]["net"],report["all"]["net"])<=0
        if k==3:
            np.testing.assert_array_equal(known,obs)
            stop=min(report["native"]["net"],report["all"]["net"])<=0
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["native"]["net"],report["all"]["net"],report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if len(sys.argv)==2:
            worker(sys.argv[1])
        else:
            main()
