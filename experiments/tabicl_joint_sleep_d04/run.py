"""Factor the transport forecast through the joint distribution of sleep and transport."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

STUDY = "tabicl_joint_sleep_d04"
OUT = ART / STUDY
REPORT = ROOT / "reports" / STUDY
VERSION = "rank_first_sleep_conditioned_tabicl"


def fit(tag, kind):
    import torch
    from experiments.tababax_probe_d03.run import read_rows
    from experiments.tabicl_row_representation_d03.run import estimator
    torch.set_num_threads(1)
    split = "full" if tag == "full" else int(tag)
    x, y, ids, initial, q = read_rows(split)
    # Missing sleep excludes a support row for both fits. Inference at missing
    # sleep uses the released champion directly and needs no invented sleep value.
    observed = x.CryoSleep.notna().to_numpy()
    s = initial[observed[initial]]
    sleep = x.CryoSleep.map({"True": 1, "False": 0}).to_numpy(dtype=float)
    np.testing.assert_array_equal(np.isfinite(sleep), observed)
    t = q[observed[q]]
    if kind=="joint":
        target = 2*sleep[s].astype(int) + y[s]
        predictors = x.drop(columns="CryoSleep")
        width = 4
    else:
        assert kind=="binary"
        target, predictors, width = y[s], x, 2
    model = estimator(4,False)
    model.fit(predictors.iloc[s],target)
    np.testing.assert_array_equal(model.classes_, np.arange(width))
    p = model.predict_proba(predictors.iloc[t]).astype(float)
    assert p.shape == (len(t), width) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(axis=1),1,rtol=0,atol=1e-5)
    path=OUT/f"{tag}_{kind}.npz"
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, support=ids[s], y=y[s], states=sleep[s], query=t, ids=ids[t],
                        query_states=sleep[t].astype(int), p=p)
    tmp.replace(path)


def predict(tag, ids, y, base):
    for kind in ("binary","joint"):
        if not (OUT/f"{tag}_{kind}.npz").exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",__file__,tag,kind],check=True)
    with np.load(OUT/f"{tag}_binary.npz") as direct,np.load(OUT/f"{tag}_joint.npz") as joint:
        for key in ("support","y","states","query","ids","query_states"):
            np.testing.assert_array_equal(direct[key],joint[key])
        t, joint_p = joint["query"],joint["p"]
        np.testing.assert_array_equal(ids[t],joint["ids"])
        b = direct["p"][:,1]
        s = 2*joint["query_states"]
        i = np.arange(len(t))
        mass = joint_p[i,s]+joint_p[i,s+1]
        assert np.all(mass>0)
        conditional = joint_p[i,s+1]/mass
        marginal = joint_p[:,1]+joint_p[:,3]
    name = "full" if tag=="full" else f"fold{tag}"
    with np.load(ART/"tabicl_cluster_context_d02"/f"{name}_ordinary.npz") as original:
        q = original["ask"]
        np.testing.assert_array_equal(ids[q],original["query_ids"])
    u = np.searchsorted(q,t)
    np.testing.assert_array_equal(q[u],t)
    a,c = (np.full(len(q),.5) for _ in range(2))
    a[u],c[u] = b,conditional
    score = replay(base[q],a,c,.5,1e-7)
    # The generic odds round trip can round or clip an extreme unchanged probability.
    # The declared intervention only concerns known sleep, so preserve other rows exactly.
    observe = np.zeros(len(q),dtype=bool)
    observe[u] = True
    score[~observe] = base[q[~observe]]
    return q,t,a,c,observe,score,dict(minimum_joint_state_mass=float(mass.min()),
                native=None if tag=="full" else comparison(y[t],b,conditional),
                conditional_vs_marginal=None if tag=="full" else comparison(y[t],marginal,conditional))


def main():
    ids,y,base,known,later = load_crossed_region()
    n = len(y)
    oof = np.full(n,np.nan)
    report = dict(reference=59326492,folds={},method="Given all fields other than observed CryoSleep, "
                  "TabICL fits four joint sleep/transport labels on the known-sleep subset of the ordinary support. "
                  "Condition its joint probabilities on actual sleep. Compare to binary TabICL with observed "
                  "sleep included on identical passengers. Apply half the log odds difference to the champion.")
    for k in (4,0,1,2,3):
        q,t,a,c,obs,p,measure = predict(str(k),ids,y,base)
        oof[q]=p
        valid=np.isfinite(oof)
        report["folds"][k]=dict(**measure,paired=comparison(y[q],base[q],p),known_sleep=len(t))
        report["all"]=comparison(y[valid],base[:n][valid],oof[valid])
        report["later"]=comparison(y[later],base[:n][later],oof[later])
        net=sum(s["native"]["net"] for s in report["folds"].values())
        stop=(k==0 and max(net,report["all"]["net"])<=0)
        if k==3:
            np.testing.assert_array_equal(valid,known)
            stop=report["all"]["net"]<=0
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["all"]["net"],net,report["status"],flush=True)
        if stop:
            return
    q,t,a,c,obs,score,_=predict("full",ids,y,base)
    np.testing.assert_array_equal(q,np.arange(n,len(ids)))
    # Use identical .5/.5 terms for unknown-sleep rows when freezing. This gives
    # the same decisions as copying their champion probability directly.
    restored=replay(base[q],a,c,.5,1e-7)
    np.testing.assert_array_equal(restored>=.5,score>=.5)
    report["unchanged_missing_sleep"]=int(np.sum(~obs))
    report["changed_vs_59326492"]=int(((restored>=.5)!=(base[q]>=.5)).sum())
    freeze(ids[q],base[q],a,c,restored,report,version=VERSION)


if __name__=="__main__":
    for directory in (OUT,REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if len(sys.argv)==3:
            fit(sys.argv[1],sys.argv[2])
        else:
            main()
