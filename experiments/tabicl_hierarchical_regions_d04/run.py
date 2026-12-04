"""Test nested KMeans regions in the exact published TabICL representation."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region, representation_contexts

TAG="tabicl_hierarchical_regions_d04"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG
SOURCE=ART/"tabicl_row_representation_d03"
VERSION="rank_first_tabicl_parent_child_regions"
PARENT="proposal_rank_first_eight_region_plus_tabicl_representation"


def worker(tag,part):
    subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",str(Path(__file__).with_name("worker.py")),tag,str(part)],check=True)


def forecast(tag,ids,q,ordinary,parent_expert,eight,official,weight,clip):
    geom=OUT/f"{tag}_geometry.npz"
    if not geom.exists():
        worker(tag,"geometry")
    original=SOURCE/f"{tag}_geometry.npz"
    with np.load(geom) as new, np.load(original) as old:
        assert new["source_hash"].item()==sha256(original)
        np.testing.assert_array_equal(new["q"],q)
        np.testing.assert_array_equal(new["anchor"],old["anchor"])
        np.testing.assert_array_equal(new["parent"],old["assign"])
        np.testing.assert_array_equal(new["ids"],ids[q])
        support=new["support"]
        route=new["routes"]
        parents=old["support"]
        pool=new["train"]
    group=np.array([p[:4] for p in ids])
    assert not np.intersect1d(group[q],group[pool]).size
    recovered,child=(np.full(len(q),np.nan) for _ in range(2))
    peak=0.
    overlaps=[]
    for idx in range(12):
        c,j=divmod(idx,2)
        m=route==idx
        f=OUT/f"{tag}_child{idx}.npz"
        if not f.exists():
            worker(tag,idx)
        with np.load(f) as z:
            np.testing.assert_array_equal(z["q"],q[m])
            np.testing.assert_array_equal(z["support_ids"],ids[support[c,j]])
            np.testing.assert_array_equal(z["ids"],ids[q[m]])
            assert len(np.unique(support[c,j]))==2048 and np.isin(support[c,j],pool).all()
            child[m]=z["p"]
            peak=max(peak,float(z["peak"]))
        overlaps.append(len(np.intersect1d(parents[c],support[c,j])))
        if j==0:
            parent_mask=route//2==c
            with np.load(SOURCE/f"{tag}_cluster{c}.npz") as z:
                np.testing.assert_array_equal(z["support"],parents[c])
                np.testing.assert_array_equal(z["query"],q[parent_mask])
                recovered[parent_mask]=z["p"]
    np.testing.assert_array_equal(recovered,parent_expert)
    np.testing.assert_array_equal(official[q],replay(eight[q],ordinary,parent_expert,weight,clip))
    assert np.isfinite(child).all()
    average=(parent_expert+child)/2
    mix=replay(eight[q],ordinary,average,weight,clip)
    only=replay(eight[q],ordinary,child,weight,clip)
    scores=dict(parent=official[q],mix=mix,child_only=only,native_parent=parent_expert,native_child=child,native_average=average)
    np.savez_compressed(OUT/f"{tag}_aggregate.npz",ids=ids[q],q=q,route=route,eight=eight[q],ordinary=ordinary,**scores)
    return scores,dict(parent_child_support_overlap=overlaps,
                       mean_overlap=float(np.average(overlaps,weights=np.bincount(route,minlength=12))),
                       expert_peak_mib=peak)


def paired(target,scores):
    compare=(("mix_vs_champion","parent","mix"),("child_vs_champion","parent","child_only"),
             ("mix_vs_child","child_only","mix"),("native_mix_vs_parent","native_parent","native_average"),
             ("native_child_vs_parent","native_parent","native_child"))
    return {name:comparison(target,scores[a],scores[b]) for name,a,b in compare}


def main():
    ids,y,official,known,later=load_crossed_region()
    rid,truth,eight,mask,late=load_eight_region()
    for a,b in zip((rid,truth,mask,late),(ids,y,known,later)):
        np.testing.assert_array_equal(a,b)
    contexts=list(representation_contexts(ids,len(y),known))
    with np.load(ART/PARENT/"prediction_packet.npz") as z:
        weight,clip=z["weight"].item(),z["clip"].item()
    report=dict(reference="59326492",design="Refit the original six parents and verify identical memberships in the 2,048-person supports and identical query assignments. Two child centers are fitted by KMeans within each parent's eligible training bookings in the original 32 PC space. For each child retrieve the nearest 2,048 from all eligible training passengers. The primary forecast averages the two native probabilities (parent and its selected child) before applying the unchanged scored TabICL regional correction.",
                gate="Stop after folds 4 and 0 when both accuracy deltas of the primary forecast are nonpositive. Run full fit only when the five-fold pooled accuracy improves over 59326492.",folds={})
    archive={}
    OUT.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    for k in (4,0,1,2,3):
        q,ordinary,expert=contexts[k]
        scores,checks=forecast(f"fold{k}",ids,q,ordinary,expert,eight,official,weight,clip)
        for key, value in scores.items():
            if key not in archive:
                archive[key]=np.full(len(y),np.nan)
            archive[key][q]=value
        obs=np.isfinite(archive["mix"])
        report["folds"][str(k)]=dict(**paired(y[q],scores),**checks)
        report["combined"]=paired(y[obs],{key:a[obs] for key,a in archive.items()})
        report["status"]="running"
        if k==0 and max(s["mix_vs_champion"]["net"] for s in report["folds"].values())<=0:
            report["status"]="retired_after_two_folds"
        if k==3:
            np.testing.assert_array_equal(obs,known)
            report["status"]="eligible" if report["combined"]["mix_vs_champion"]["net"]>0 else "retired_after_five_folds"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["combined"]["mix_vs_champion"]["net"],report["status"],flush=True)
        if report["status"].startswith("retired"):
            return
    q,ordinary,expert=contexts[-1]
    np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    scores,checks=forecast("full",ids,q,ordinary,expert,eight,official,weight,clip)
    report["full"]=dict(**checks,changed_vs_59326492=int(((scores["mix"]>=.5)!=(official[q]>=.5)).sum()),
                         aggregate_sha256=sha256(OUT/"full_aggregate.npz"))
    report["status"]="frozen"
    freeze(ids[q],eight[q],ordinary,scores["native_average"],scores["mix"],report,version=VERSION,weight=weight,clip=clip)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(1):
        main()
