"""Remove residual class imbalance in the regional versus ordinary TabICL supports."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.soft_context_labels import CATEGORIES, teacher_scores
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from experiments.regional_overlap_d04.run import shuffled_by_booking
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_crossed_region

STUDY = "tabicl_support_prevalence_d04"
OUT = ART/STUDY
REPORT = ROOT/"reports"/STUDY
VERSION = "rank_first_tabicl_support_prevalence"


def offsets(selected, assumed, truth, shuffled):
    # All three use the same context and the same edge smoothing.
    mean = (assumed[selected].sum()+.5)/(len(selected)+1)
    fraction = (truth[selected].sum()+.5)/(len(selected)+1)
    displaced = mean + shuffled[selected].sum()/(len(selected)+1)
    assert 0 < displaced < 1
    return np.array([logit(fraction)-logit(mean),logit(displaced)-logit(mean),logit(fraction)])


def main():
    x,y,groups,ids=load_manifest()
    roster,truth,base,known,late=load_crossed_region()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,truth)
    for col in CATEGORIES:
        x[col]=x[col].fillna("__MISSING__").astype(str)
    n=len(y)
    with np.load(DESIGN/"design.npz") as z:
        fold,hold=z["folds"][0,:n],z["reserved"][:n]
        np.testing.assert_array_equal(ids,z["ids"])
    all_p=np.full((len(ids),3),np.nan)
    names=("centered","shuffled","raw_prevalence")
    report=dict(reference=59326492,method="Use three booking-held inner CatBoost fits to predict each "
                "eligible training outcome. For each TabICL support compare the observed proportion positive "
                "to its expected proportion given its features. Subtract half the regional-minus-ordinary "
                "excess in log odds from the scored model. Match controls using observed class rates alone "
                "and expected rates plus residuals displaced between same-size bookings.",folds={})
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        train=np.arange(n) if k=="full" else np.flatnonzero(~hold & (fold!=k))
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (fold==k))
        assert not np.intersect1d(groups[q],groups[train]).size
        teacher=teacher_scores(tag,x,y,ids,groups,train,train,cache_dir=OUT)
        perm_res,_=shuffled_by_booking(y[train]-teacher,groups[train],ids[train])
        expected,null=(np.full(n,np.nan) for _ in range(2))
        expected[train],null[train]=teacher,perm_res
        with np.load(ART/"tabicl_cluster_context_d02"/f"{tag}_ordinary.npz") as regular:
            support=regular["support"]
            np.testing.assert_array_equal(ids[support],regular["support_ids"])
            np.testing.assert_array_equal(y[support],regular["support_labels"])
            np.testing.assert_array_equal(q,regular["ask"])
            ordinary=offsets(support,expected,y,null)
        with np.load(ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz") as g:
            np.testing.assert_array_equal(g["train"],train)
            np.testing.assert_array_equal(g["query"],q)
            regional=np.vstack([offsets(s,expected,y,null) for s in g["support"]])[g["assign"]]
        assert np.isfinite(regional).all()
        all_p[q]=replay(base[q,None],expit(regional),expit(ordinary),.5,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((all_p[q,0]>=.5)!=(base[q]>=.5)).sum())
            freeze(ids[q],base[q],expit(regional[:,0]),np.full(len(q),expit(ordinary[0])),
                   all_p[q,0],report,version=VERSION)
            break
        report["folds"][k]={name:comparison(y[q],base[q],all_p[q,i]) for i,name in enumerate(names)}
        if k==3:
            np.testing.assert_array_equal(np.isfinite(all_p[:n,0]),known)
            for scope,m in (("all",known),("later",late)):
                report[scope]={name:comparison(y[m],base[:n][m],all_p[:n,i][m]) for i,name in enumerate(names)}
            r=report["all"]
            report["eligible"]=r["centered"]["net"]>max(0,r["shuffled"]["net"],r["raw_prevalence"]["net"])
            (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
            print(report["eligible"],{name:r[name]["net"] for name in names},flush=True)
            if not report["eligible"]:
                break


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(2):
        main()
