"""Replace the original global probabilities with the actual booking-weighted global fit."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03 import booking_multiplicity as weighted
from experiments.causilo_full_control_d03.run import comparison,load_validation,load_test
from experiments.causilo_seed_base_d03.run import score
from experiments.lightpfn_d02.run import load_manifest,model_factory
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_four_member
import pandas as pd

VERSION="rank_first_booking_weighted_global"
REPORT=ROOT/"reports/causilo_booking_multiplicity_d03/weighted_base.json"


def freeze(ids,parent,base,parts,result):
    directory=ART/("proposal_"+VERSION)
    signed=ROOT/"reports"/("proposal_"+VERSION)
    for d in (directory,signed):
        d.mkdir(exist_ok=True)
    packet=directory/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,weighted=base,**parts)
    probability=score(base,*parts.values())
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        restored=score(z["weighted"],*(z[k] for k in parts))
    np.testing.assert_array_equal(probability,restored)
    csv=directory/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=probability>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids,probability=probability,reload_probability=restored)).to_csv(directory/"test_probabilities.csv",index=False)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=8693,
                  changed=int(((probability>=.5)!=(parent>=.5)).sum()),model_sha256=sha256(packet),reload_difference=0)
    assert manifest["valid"]
    for d in (directory,signed):
        for key,value in (("manifest",manifest),("selection",result)):
            (d/f"{key}.json").write_text(json.dumps(value,indent=2)+"\n")


def main(evaluate_only=False):
    ids,y,parent,known,later=load_four_member()
    n=len(y)
    ordinary,full,local,folds=load_validation(ids,y,known)
    with np.load(ART/"dec02_audit_exact_profile_donors/aligned.npz") as past:
        np.testing.assert_array_equal(past["ids"],ids)
        votes=past["parent"]
    with np.load(ART/"causilo_cluster_context_d02/aligned.npz") as one:
        parts=(votes[:n],one["conditioned"],one["original"],local,ordinary)
    np.testing.assert_array_equal(score(full,*parts)[known],parent[:n][known])
    w,p=(np.full(n,np.nan) for _ in range(2))
    for k in (4,0,1,2,3):
        q=np.flatnonzero(known & (folds==k))
        for suffix,array in (("bookings",w),("shuffled",p)):
            with np.load(weighted.OUT/f"{k}_{suffix}.npz") as z:
                np.testing.assert_array_equal(z["query"],ids[q])
                array[q]=z["p"]
    np.testing.assert_array_equal(np.isfinite(w),known)
    np.testing.assert_array_equal(np.isfinite(p),known)
    revised,null=score(w,*parts),score(p,*parts)
    result=dict(version=VERSION,reference=59260190,method="Use the four-member full estimator with a second copy of solo passengers as the entire global probability. Keep the scored 2:1 historical vote, local expert and ordinary control fixed. A separately fitted control shuffles copies within each training class.")
    masks=dict(all=known,later=later,**{f"fold{k}":known & (folds==k) for k in range(5)})
    for name,a,b in (("weighted_global",parent[:n],revised),("shuffled_global",parent[:n],null),
                     ("weighted_against_shuffled",null,revised),("raw_global",full,w)):
        result[name]={scope:comparison(y[m],a[m],b[m]) for scope,m in masks.items()}
    result["eligible"]=result["weighted_global"]["all"]["net"]>0 and result["weighted_against_shuffled"]["all"]["net"]>0
    REPORT.write_text(json.dumps(result,indent=2)+"\n")
    print(result["eligible"],{k:(result[k]["all"]["net"],result[k]["later"]["net"]) for k in ("weighted_global","weighted_against_shuffled","raw_global")},flush=True)
    if evaluate_only or not result["eligible"]:
        return
    x,truth,groups,roster=load_manifest()
    np.testing.assert_array_equal(y,truth)
    np.testing.assert_array_equal(ids,roster)
    train,q=np.arange(n),np.arange(n,len(ids))
    cnt,_=weighted.counts(groups[train],y)
    base=weighted.infer(model_factory("causilo_full"),x,y,ids,train,q,cnt,weighted.OUT/"full_bookings.npz")
    ordinary,old,local=load_test(ids,n)
    with np.load(ART/"proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids[q])
        parts=dict(vote=votes[q],cluster1=z["cluster1"],ordinary1=z["ordinary1"],cluster4=local,ordinary4=ordinary)
    np.testing.assert_array_equal(score(old,*parts.values()),parent[q])
    freeze(ids[q],parent[q],base,parts,result)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--evaluate-only",action="store_true")
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main(parser.parse_args().evaluate_only)
