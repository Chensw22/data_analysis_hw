"""Compare paired binary target encodings on the six scored Causilo regions."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_four_member,load_eight_region,load_crossed_region,representation_contexts

TAG="causilo_regional_label_pair_d04"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG
MODELS=("four","forward","reverse","mean","regional_parent","regional_candidate","crossed_parent","crossed_candidate")


def forecast(tag, ids, contexts, parent4, region, cross, params):
    q,ordinary,expert=contexts
    r4,first,second=(np.full(len(q),np.nan) for _ in range(3))
    for c in range(6):
        file=f"{tag}_cluster{c}.npz"
        eight_path=ART/"causilo_eight_context_members_d03"/file
        four_path=ART/"causilo_four_member_context_d02"/file
        if not (OUT/file).is_file():
            subprocess.run([str(ROOT/".venv-mitra/bin/python"),"-Bu",str(Path(__file__).with_name("worker.py")),tag,
                            str(c)],check=True)
        with np.load(OUT/file) as second_run,np.load(eight_path) as eight,np.load(four_path) as four:
            assert str(second_run["reference_sha"])==sha256(eight_path)
            assert str(eight["source_sha256"])==sha256(four_path)
            assert bool(second_run["features_equal"]) and int(second_run["seed"])==441
            j=second_run["query"]
            for left,right in ((j,eight["q"]), (j,four["query"]), (ids[j],second_run["query_ids"]),
                               (four["train"],second_run["support"]), (ids[four["train"]],second_run["support_ids"])):
                np.testing.assert_array_equal(left,right)
            pos=np.searchsorted(q,j)
            np.testing.assert_array_equal(q[pos],j)
            assert np.isnan(first[pos]).all()
            r4[pos],first[pos],second[pos]=four["p"],eight["p"],second_run["p"]
    assert all(np.isfinite(p).all() for p in (r4,first,second))
    mean=(first+second)/2
    np.testing.assert_array_equal(replay(parent4[q],r4,first,.5,1e-7),region[q])
    regional=replay(parent4[q],r4,mean,.5,1e-7)
    np.testing.assert_array_equal(replay(region[q],ordinary,expert,*params),cross[q])
    crossed=replay(regional,ordinary,expert,*params)
    scores=dict(zip(MODELS,(r4,first,second,mean,region[q],regional,cross[q],crossed)))
    np.savez_compressed(OUT/f"{tag}_aggregate.npz",query=q,ids=ids[q],parent4=parent4[q],ordinary=ordinary,expert=expert,**scores)
    return scores


def assess(y,scores):
    return {name:comparison(y,scores[a],scores[b]) for name,a,b in (
        ("native_pair","forward","mean"),("native_reverse","forward","reverse"),
        ("vs_59325896","regional_parent","regional_candidate"),
        ("vs_59326492","crossed_parent","crossed_candidate"))}


def seed_comparison(tag, y, ids, score):
    path=ART/"causilo_region_second_seed_d04"/f"{tag}_aggregate.npz"
    if not path.is_file():
        return None
    with np.load(path) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        np.testing.assert_array_equal(z["champion"],score["regional_parent"])
        np.testing.assert_array_equal(z["seed441"],score["forward"])
        a,b=(z["candidate"]>=.5)!=(z["champion"]>=.5),(score["regional_candidate"]>=.5)!=(z["champion"]>=.5)
        return dict(pair_vs_changed_seed=comparison(y,z["candidate"],score["regional_candidate"]),
                    changed_by_both=int((a&b).sum()),only_seed=int((a&~b).sum()),only_pair=int((b&~a).sum()))


def freeze(key, ids, p, params, evidence):
    version="rank_first_label_paired_"+key+"_eight_regions"
    name="proposal_"+version
    dest,signed=ART/name,ROOT/"reports"/name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet=dest/"prediction_packet.npz"
    with np.load(OUT/"full_aggregate.npz") as z:
        payload={k:z[k] for k in ("ids","parent4","four","forward","reverse","ordinary","expert")}
    if not packet.exists():
        np.savez_compressed(packet,**payload,use_crossed=key=="crossed",tabicl_params=params)
    with np.load(packet) as z:
        for k,v in payload.items():
            np.testing.assert_array_equal(z[k],v)
        replayed=replay(z["parent4"],z["four"],(z["forward"]+z["reverse"])/2,.5,1e-7)
        if z["use_crossed"]:
            replayed=replay(replayed,z["ordinary"],z["expert"],*z["tabicl_params"])
    np.testing.assert_array_equal(replayed,p)
    table=dest/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=p>=.5)).to_csv(table,index=False)
    out=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=p,reload_probability=replayed)).to_csv(out,index=False)
    recovered=pd.read_csv(out,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(p,recovered.probability)
    np.testing.assert_array_equal(replayed,recovered.reload_probability)
    check=validate_submission(table,ROOT/"data/official/test.csv")
    receipt=[j.get("submission_ref") for f in (ROOT/"reports").glob("*/online_attempts/*.json")
             if (j:=json.loads(f.read_text())).get("file_sha256")==check["sha256"]]
    other=[str(f.parent.name) for f in ART.glob("proposal_*/submission.csv") if f!=table and sha256(f)==check["sha256"]]
    if receipt or other:
        return dict(duplicate_receipts=receipt,duplicate_exports=other)
    manifest=dict(**check,version=version,model_sha256=sha256(packet),reload_difference=0,training_rows=8693,
                  parent_submission_ref="59326492" if key=="crossed" else "59325896")
    for folder in (dest,signed):
        for filename,obj in (("manifest",manifest),("selection",dict(evidence,version=version,key=key))):
            (folder/f"{filename}.json").write_text(json.dumps(obj,indent=2)+"\n")
    return manifest


def run():
    ids,y,region,known,later=load_eight_region()
    base=[]
    for loader in (load_four_member,load_crossed_region):
        r,labels,p,mask,late=loader()
        for a,b in ((r,ids),(labels,y),(known,mask),(late,later)):
            np.testing.assert_array_equal(a,b)
        base.append(p)
    parent4,cross=base
    n=len(y)
    contexts=list(representation_contexts(ids,n,known))
    with np.load(ART/"proposal_rank_first_eight_region_plus_tabicl_representation/prediction_packet.npz") as z:
        params=(float(z["weight"]),float(z["clip"]))
    fingerprint=json.loads((ART/"causilo_d02/pin.json").read_text())[1]["lfs"]["oid"]
    assert sha256(ART/"causilo_d02/model.safetensors")==fingerprint
    report=dict(reference=["59325896","59326492"],checkpoint_sha256=fingerprint,folds={},seed_control={},
                method="Fit each fixed 2048-row regional eight-member Causilo classifier using 1-y and take class zero as Transported=True. Average native probabilities of the same 8 feature views with the two encodings. Preserve original ordinary control and all later layers. Each nonempty region verifies author dataset preparation directly before computing probabilities.",
                gate="After fold4 and fold0 stop if all four folded champion changes are nonpositive and pooled native accuracy and log loss do not improve. After five folds freeze a reference only if its pooled net is positive and either the later fold is nonnegative or three folds gain. Suppress identical exports.")
    pooled={k:np.full(n,np.nan) for k in MODELS}
    for k in (4,0,1,2,3):
        tag=f"fold{k}"
        q=contexts[k][0]
        p=forecast(tag,ids,contexts[k],parent4,region,cross,params)
        for key in MODELS:
            pooled[key][q]=p[key]
        used=np.isfinite(pooled["mean"])
        result=assess(y[q],p)
        report["folds"][k]=result
        control=seed_comparison(tag,y[q],ids[q],p)
        if control is not None:
            report["seed_control"][k]=control
        report["pooled"]=assess(y[used],{key:v[used] for key,v in pooled.items()})
        native=report["pooled"]["native_pair"]
        sides=("vs_59325896","vs_59326492")
        stop=(k==0 and all(j[s]["net"]<=0 for j in report["folds"].values() for s in sides)
              and native["net"]<=0 and native["after_log_loss"]>=native["before_log_loss"])
        report["status"]="retired_pilot" if stop else "running"
        if k==3:
            np.testing.assert_array_equal(used,known)
            eligible=[key for s,key in zip(sides,("regional","crossed")) if report["pooled"][s]["net"]>0 and
                      (report["folds"][4][s]["net"]>=0 or sum(j[s]["net"]>0 for j in report["folds"].values())>=3)]
            report["eligible"]=eligible
            report["status"]="eligible" if eligible else "retired"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,[(s,result[s]["net"]) for s in ("native_pair",*sides)],report["status"],flush=True)
        if report["status"].startswith("retired"):
            return
    p=forecast("full",ids,contexts[5],parent4,region,cross,params)
    report["exports"]={}
    for key in eligible:
        if np.any((p[key+"_candidate"]>=.5)!=(p[key+"_parent"]>=.5)):
            report["exports"][key]=freeze(key,ids[n:],p[key+"_candidate"],params,report)
    report["status"]="finished"
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        run()
