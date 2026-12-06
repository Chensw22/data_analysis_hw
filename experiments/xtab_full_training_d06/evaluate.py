"""Evaluate fixed primary log-odds transfers and matched direct probability blends."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.xtab_d06.evaluate import metrics, paired
from kaggle_workflow import validate_submission

ART=ROOT/"artifacts/xtab_full_training_d06"
CACHE=ROOT/"artifacts/xtab_d06"
REPORT=ROOT/"reports/xtab_full_training_d06"
STATES=("zero","pretrained")
SOURCE=("iter_0","iter_2k")
ARMS=tuple(f"{mode}_{state}" for mode in ("quarter","direct_all") for state in STATES)


def scores(center,small,large):
    p={"center":center}
    for name,a,b in zip(STATES,small,large):
        p[f"small_{name}"]=a
        p[f"all_{name}"]=b
        p[f"direct_small_{name}"]=.8*center+.2*a
        p[f"direct_all_{name}"]=.8*center+.2*b
        p[f"quarter_{name}"]=replay(center,a,b,.25,1e-7)
    return p


def read(tag,roster):
    with np.load(CACHE/f"{tag}.npz") as small,np.load(ART/f"{tag}.npz") as large:
        q=large["query"]
        np.testing.assert_array_equal(q,small["query"])
        for z in (small,large):
            np.testing.assert_array_equal(z["query_ids"],roster[q])
        assert np.isin(small["support"],large["support"]).all()
        return q,np.stack([small[n] for n in SOURCE]),np.stack([large[n] for n in SOURCE])


def measure(y,center,small,large,members):
    p=scores(center,small,large)
    vs={}
    for n in ARMS:
        vs[n+"_vs_center"]=paired(y,p[n],center)
    for a,b in [(f"all_{n}",f"small_{n}") for n in STATES]+[
        (f"{prefix}_pretrained",f"{prefix}_zero") for prefix in ("small","all","quarter","direct_all")
    ]+[(f"direct_all_{n}",f"direct_small_{n}") for n in STATES]:
        vs[f"{a}_vs_{b}"]=paired(y,p[a],p[b])
    right=(members>=.5)==y
    slices={}
    for n,m in (("four_wrong",~right.any(0)),("four_correct",right.all(0)),("four_disagree",right.any(0)&~right.all(0))):
        slices[n]=dict(rows=int(m.sum()),paired={arm:paired(y[m],p[arm][m],center[m]) for arm in ARMS})
    return dict(rows=len(y),metrics={n:metrics(y,v) for n,v in p.items()},pairs=vs,slices=slices)


def export(eligible,ids,y,center):
    if not eligible or not (ART/"full.npz").exists(): return {}
    q,a,b=read("full",ids)
    np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    p=scores(center[q],a,b)
    result={}
    for arm in eligible:
        path=ART/f"{arm}.csv"
        pd.DataFrame(dict(PassengerId=ids[q],Transported=p[arm]>=.5)).to_csv(path,index=False)
        q2,a2,b2=read("full",ids)
        check=scores(center[q2],a2,b2)[arm]
        csv=pd.read_csv(path,dtype={"PassengerId":str})
        np.testing.assert_array_equal(q2,q)
        np.testing.assert_array_equal(ids[q2],csv.PassengerId)
        np.testing.assert_array_equal(check,p[arm])
        np.testing.assert_array_equal(check>=.5,csv.Transported)
        result[arm]=dict(manifest=validate_submission(path,ROOT/"data/official/test.csv"),
                         changes=int(((check>=.5)!=(center[q]>=.5)).sum()),
                         path=str(path.relative_to(ROOT)))
    return result


def main():
    ids,y,members,known,late=load_members()
    center=members.mean(0)
    small=np.full((2,len(y)),np.nan);large=small.copy()
    fold=np.full(len(y),-1)
    fold_fit={}
    for i in range(5):
        tag=f"fold{i}"
        q,a,b=read(tag,ids)
        assert np.all(fold[q]==-1)
        fold[q],small[:,q],large[:,q]=i,a,b
        details=json.loads((REPORT/f"{tag}.json").read_text())
        fold_fit[tag]={k:details[k] for k in ("support","query","old_steps","new_steps","peak_rss_mib","shared_bookings")}
    np.testing.assert_array_equal(fold>=0,known)
    np.testing.assert_array_equal(fold==4,late)
    assert np.isfinite(small[:,known]).all() and np.isfinite(large[:,known]).all()
    with np.load(CACHE/"pilot.npz") as z:
        explore=np.zeros(len(y),dtype=bool);explore[z["query"]]=True
        np.testing.assert_array_equal(z["query_ids"],ids[z["query"]])
        assert (fold[explore]==3).all()
    scopes={"excluding_pilot":known&~explore,"all":known,"late":late,"pilot_overlap":explore,
            **{f"fold{i}":fold==i for i in range(5)}}
    evaluated={n:measure(y[m],center[:len(y)][m],small[:,m],large[:,m],members[:,:len(y)][:,m]) for n,m in scopes.items()}
    eligible=[]
    for arm in ARMS:
        e,o,l=[evaluated[n]["pairs"][arm+"_vs_center"]["net"] for n in ("excluding_pilot","all","late")]
        if e>0 and o>0 and l>=0:eligible.append(arm)
    report=dict(members=MEMBERS,protocol_sha256=hashlib.sha256((REPORT/"protocol.json").read_bytes()).hexdigest(),
                scopes=evaluated,eligible=eligible,fold_fit=fold_fit,local_replay=export(eligible,ids,y,center))
    (REPORT/"evaluation.json").write_text(json.dumps(report,indent=2)+"\n")
    print({n:[r["pairs"][arm+"_vs_center"]["net"] for arm in ARMS] for n,r in evaluated.items()},eligible)


if __name__=="__main__":
    main()
