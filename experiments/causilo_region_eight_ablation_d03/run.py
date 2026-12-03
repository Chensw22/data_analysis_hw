"""Ablate the two independent four-to-eight-member changes in the published Causilo contrast."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_four_member_context_d02 import eight_context_members as eight
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import load_four_member,verified_packet

ART=ROOT/"artifacts"
REPORT=ROOT/"reports/causilo_region_eight_ablation_d03"
PARENT="proposal_rank_first_four_member_cluster_exploratory"
VERSION="rank_first_eight_region_four_ordinary"
CLIP=1e-7


def odds(v):
    return logit(np.clip(v,CLIP,1-CLIP))


def verify_previous(recomputed, archived):
    for key,value in archived.items():
        if key.endswith("log_loss"):
            np.testing.assert_allclose(recomputed[key],value,rtol=0,atol=2e-8)
        else:
            assert recomputed[key]==value


def region_only(base,old,new):
    return expit(odds(base)+.5*(odds(new)-odds(old)))


def measured(y,base,l4,l8,o4,o8,m):
    target=y[m]
    p=base[m]
    l4,l8,o4,o8=(v[m] for v in (l4,l8,o4,o8))
    reg=region_only(p,l4,l8)
    control=expit(odds(p)-.5*(odds(o8)-odds(o4)))
    joint=eight.four.replacement(p,l8,o8,l4,o4)
    direct=expit(odds(p)+.5*(odds(l8)-odds(l4))-.5*(odds(o8)-odds(o4)))
    np.testing.assert_allclose(joint,direct,atol=1e-15,rtol=0)
    def calc(a,b): return comparison(target,a,b)
    b,r,j=p>=.5,reg>=.5,joint>=.5
    crossing=r!=b
    disappeared=crossing & (j==b)
    added=(r==b) & (j!=b)
    native_cross=(l4>=.5)!=(l8>=.5)
    return dict(region_only=calc(p,reg),ordinary_only=calc(p,control),both=calc(p,joint),
                region_only_vs_both=calc(joint,reg),ordinary_only_vs_both=calc(joint,control),
                raw_regional=calc(l4,l8),raw_ordinary=calc(o4,o8),
                counts=dict(native_regional_flips=int(native_cross.sum()),
                            native_regional_flips_also_changed_champion=int((native_cross & crossing).sum()),
                            regional_fixes_undone_by_denominator=int((disappeared & (r==target)).sum()),
                            regional_harms_undone_by_denominator=int((disappeared & (r!=target)).sum()),
                            new_fixes_from_denominator=int((added & (j==target)).sum()),
                            new_harms_from_denominator=int((added & (j!=target)).sum())))


def local(ids,y,base,known,late,x,groups):
    n=len(y)
    l4,l8,o4,o8=(np.full(n,np.nan) for _ in range(4))
    with np.load(eight.four.BANK/"design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,reserved=z["folds"][0,:n],z["reserved"][:n]
    with np.load(eight.four.OUT/"aligned.npz") as archived:
        np.testing.assert_array_equal(ids[:n],archived["ids"])
        a4,b4=archived["cluster4"],archived["ordinary4"]
    for k in range(5):
        train=np.flatnonzero((fold!=k)&~reserved)
        q=np.flatnonzero(known&(fold==k))
        rows,old,new=eight.predict(f"fold{k}_ordinary",x,y,groups,ids,train)
        np.testing.assert_array_equal(rows,q)
        np.testing.assert_array_equal(old,b4[q])
        o4[q],o8[q]=old,new
        for c in range(6):
            rows,old,new=eight.predict(f"fold{k}_cluster{c}",x,y,groups,ids,train)
            assert np.isin(rows,q).all() and np.isnan(l8[rows]).all()
            np.testing.assert_array_equal(old,a4[rows])
            l4[rows],l8[rows]=old,new
    for v in (l4,l8,o4,o8):
        np.testing.assert_array_equal(np.isfinite(v),known)
    scopes={"all":known,"later":late,"early":known&~late,**{f"fold{k}":known&(fold==k) for k in range(5)}}
    return {name:measured(y,base[:n],l4,l8,o4,o8,m) for name,m in scopes.items()}


def full(ids,y,base,x,groups,evidence):
    n=len(y)
    rows=np.arange(n,len(ids))
    packet0,prior=verified_packet(PARENT,"prediction_packet.npz","59260190","0.83376")
    np.testing.assert_array_equal(ids[rows],prior.PassengerId)
    np.testing.assert_array_equal(base[rows]>=.5,prior.Transported)
    with np.load(packet0) as z:
        np.testing.assert_array_equal(ids[rows],z["ids"])
        old=z["cluster4"]
        routing=z["assignment"]
        selected=z["selected"]
    train=np.arange(n)
    new=np.full(len(rows),np.nan)
    for c in range(6):
        name=f"full_cluster{c}"
        q,b,p=eight.predict(name,x,y,groups,ids,train)
        with np.load(eight.four.OUT/f"{name}.npz") as ref:
            np.testing.assert_array_equal(ref["train"],selected[c])
        np.testing.assert_array_equal(q,rows[routing==c])
        np.testing.assert_array_equal(old[routing==c],b)
        assert not np.intersect1d(groups[q],groups[selected[c]]).size
        new[routing==c]=p
    assert np.isfinite(new).all()
    p=region_only(base[rows],old,new)
    df=pd.DataFrame(dict(PassengerId=ids[rows],Transported=p>=.5))
    digest=hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
    receipts=[json.loads(f.read_text()) for f in (ROOT/"reports").glob("*/online_attempts/*.json")]
    duplicate=[r["submission_ref"] for r in receipts if r.get("file_sha256")==digest and r.get("submission_ref")]
    switched=(p>=.5)!=(base[rows]>=.5)
    evidence["test"]=dict(rows=len(rows),changed=int(switched.sum()),to_true=int((switched&(p>=.5)).sum()),
                          to_false=int((switched&(p<.5)).sum()),duplicate_refs=duplicate,
                          old_new_native_changes=int(np.sum((old>=.5)!=(new>=.5))),sha256=digest)
    if duplicate or not switched.any():
        return
    name="proposal_"+VERSION
    dest,signed=ART/name,ROOT/"reports"/name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet=dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[rows],parent=base[rows],old_region=old,new_region=new,weight=.5,clip=CLIP)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids[rows],z["ids"])
        restored=expit(logit(np.clip(z["parent"],z["clip"],1-z["clip"]))+z["weight"]*(
            logit(np.clip(z["new_region"],z["clip"],1-z["clip"]))-logit(np.clip(z["old_region"],z["clip"],1-z["clip"]))))
    np.testing.assert_array_equal(p,restored)
    prob=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids[rows],probability=p,reload_probability=restored)).to_csv(prob,index=False)
    read=pd.read_csv(prob,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(read.probability,p)
    np.testing.assert_array_equal(read.reload_probability,restored)
    csv=dest/"submission.csv"
    df.to_csv(csv,index=False)
    np.testing.assert_array_equal(pd.read_csv(csv).Transported,p>=.5)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=n,
                  parent_submission_ref="59260190",changed=int(switched.sum()),reload_difference=0,
                  model_sha256=sha256(packet),source_model_sha256=sha256(packet0))
    for folder in (dest,signed):
        for key,value in (("manifest",manifest),("selection",dict(version=VERSION,**evidence))):
            (folder/f"{key}.json").write_text(json.dumps(value,indent=2)+"\n")
    print("Frozen",manifest,flush=True)


def main(validation_only):
    ids,y,base,known,late=load_four_member()
    x,labels,groups,roster=eight.four.load_manifest()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,labels)
    scores=local(ids,y,base,known,late,x,groups)
    original=eight.REPORT/"results.json"
    previous=json.loads(original.read_text())
    for scope,stored in [("all",previous["all"]),("later",previous["later"])]+[
            (f"fold{k}",previous["folds"][str(k)]) for k in range(5)]:
        verify_previous(scores[scope]["both"],stored)
    verify_previous(scores["all"]["raw_regional"],previous["native_local"])
    folds=[scores[f"fold{k}"]["region_only"]["net"] for k in range(5)]
    eligible=scores["all"]["region_only"]["net"]>0 and scores["later"]["region_only"]["net"]>0 and sum(v>0 for v in folds)>=2
    report=dict(reference="59260190",source_report_sha256=sha256(original),eligible=eligible,
                design="Post-hoc ablation. Fixed half-weight difference of clipped log odds. Only regional "
                       "replacement was eligible for export before examining the ablation, retaining the "
                       "original four-member ordinary support model. All masks and scores use booking-disjoint fits.",
                results=scores)
    if eligible and not validation_only:
        full(ids,y,base,x,groups,report)
    if not validation_only or not (REPORT/"results.json").exists():
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(dict(eligible=eligible,folds=folds,all=scores["all"],later=scores["later"],test=report.get("test"))))


if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--validation-only",action="store_true")
    eight.torch.set_num_threads(2)
    with eight.threadpool_limits(2):
        main(ap.parse_args().validation_only)
