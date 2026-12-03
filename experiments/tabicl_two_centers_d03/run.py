"""Apply the original six-center geometry to the two closest four-member TabICL experts."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_cluster_context_d02 import four_members as four
from experiments.tabicl_cluster_context_d02.eight_members import paired
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import load_four_member,verified_packet
from kaggle_workflow import sha256,validate_submission

OUT=four.ART/"tabicl_two_centers_d03"
REPORT=ROOT/"reports/tabicl_two_centers_d03"
VERSION="rank_first_tabicl_two_centers"
CLIP=1.e-7


def logodds(p):
    return logit(np.asarray(p,float).clip(CLIP,1.-CLIP))


def combine(base,ordinary,first,second,w):
    local=(1.-w)*logodds(first)+w*logodds(second)
    return expit(logodds(base)+.5*(local-logodds(ordinary)))


def forecast(tag,x,y,groups,ids,t,q,base):
    geom=four.ART/"causilo_soft_clusters_d02"/("foldfull.npz" if tag=="full" else tag+".npz")
    with np.load(geom) as z:
        np.testing.assert_array_equal(z["ids"],ids[q])
        np.testing.assert_array_equal(z["train"],ids[t])
        nearest,runner,w=(z[k] for k in ("nearest_id","second_id","weight"))
        temperature=z["temperature"].item()
    assert (nearest!=runner).all() and ((w>=0)&(w<=.5)).all()
    assert not np.intersect1d(groups[t],groups[q]).size
    def prior(name):
        route=f"{tag}_{name}"
        src=four.PREVIOUS/f"{route}.npz"
        with np.load(src) as old, np.load(four.OUT/f"{route}.npz") as trained:
            assert trained["device"].item()=="cpu" and trained["source_hash"].item()==four.sha(src)
            assert (int(trained["members"]) if "members" in trained else 4)==4
            np.testing.assert_array_equal(trained["query"],old["ask"])
            np.testing.assert_array_equal(ids[old["support"]],old["support_ids"])
            np.testing.assert_array_equal(ids[old["ask"]],old["query_ids"])
            np.testing.assert_array_equal(y[old["support"]],old["support_labels"])
            return old["support"],old["ask"],trained["p"]
    _,queries,ordinary=prior("ordinary")
    np.testing.assert_array_equal(queries,q)
    first=np.full(len(q),np.nan); second=first.copy()
    for c in range(6):
        support,selected,p=prior(f"cluster{c}")
        assert len(support)==2048 and np.isin(support,t).all()
        mask=nearest==c
        np.testing.assert_array_equal(q[mask],selected)
        first[mask]=p
        positions=np.flatnonzero(runner==c)
        ask=q[positions]
        path=OUT/f"{tag}_runner{c}.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(z["support"],support)
                np.testing.assert_array_equal(z["query"],ask)
                np.testing.assert_array_equal(z["ids"],ids[ask])
                second[positions]=z["p"]
            continue
        probes=selected[:min(len(selected),3)]
        ask_and_probes=np.r_[ask,probes]
        values=np.array([],float)
        if len(ask_and_probes):
            model=four.TabICLClassifier(n_estimators=4,model_path=four.WEIGHT,checkpoint_version=four.WEIGHT.name,
                 allow_auto_download=False,device="cpu",batch_size=1,random_state=441,n_jobs=1,
                 kv_cache=False,use_amp=False,use_fa3=False)
            model.fit(x.iloc[support],y[support])
            np.testing.assert_array_equal(model.classes_,[0,1])
            values=model.predict_proba(x.iloc[ask_and_probes])[:,1].astype(float)
            np.testing.assert_allclose(values[len(ask):],p[:len(probes)],atol=5e-5,rtol=0)
        second[positions]=values[:len(ask)]
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,support=support,query=ask,ids=ids[ask],p=values[:len(ask)],
                            probe_ids=ids[probes],probe_repeat=values[len(ask):],probe_original=p[:len(probes)])
        tmp.replace(path)
        print(tag,"runner",c,len(ask),flush=True)
    assert np.isfinite(first).all() and np.isfinite(second).all()
    previous=replay(base[q],ordinary,first,.5,CLIP)
    result=combine(base[q],ordinary,first,second,w)
    np.testing.assert_allclose(expit(logodds(previous)+.5*w*(logodds(second)-logodds(first))),result,rtol=0,atol=2e-12)
    return previous,result,ordinary,first,second,w,temperature


def freeze(ids,base,ordinary,first,second,w,score,report):
    name="proposal_"+VERSION
    dest=four.ART/name; documents=ROOT/"reports"/name
    dest.mkdir(exist_ok=True); documents.mkdir(exist_ok=True)
    path=dest/"prediction_packet.npz"
    if not path.exists():
        np.savez_compressed(path,ids=ids,base=base,ordinary=ordinary,first=first,second=second,weight=w)
    with np.load(path) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        restored=combine(*(z[k] for k in ("base","ordinary","first","second","weight")))
    np.testing.assert_array_equal(restored,score)
    csv=dest/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(csv,index=False)
    probs=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(probs,index=False)
    saved=pd.read_csv(probs,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(saved.probability,score);np.testing.assert_array_equal(saved.reload_probability,score)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=8693,
                  parent_submission_ref="59295372",changed=report["test"]["changed_vs_59295372"],
                  model_sha256=sha256(path),reload_difference=0)
    for folder in (dest,documents):
        for file,values in (("manifest",manifest),("selection",dict(version=VERSION,**report))):
            (folder/f"{file}.json").write_text(json.dumps(values,indent=2)+"\n")


def run():
    OUT.mkdir(exist_ok=True); REPORT.mkdir(exist_ok=True)
    x,y,groups,ids=four.load_manifest()
    sid,truth,base,known,later=load_four_member()
    np.testing.assert_array_equal(sid,ids);np.testing.assert_array_equal(truth,y)
    assert four.sha(four.WEIGHT)=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    for c in x.select_dtypes(include=["string","object"]).columns:
        x[c]=x[c].astype(object).where(x[c].notna(),np.nan)
    n=len(y)
    with np.load(four.ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold=z["folds"][0,:n]; reserved=z["reserved"][:n]
    packet,csv=verified_packet("proposal_rank_first_four_view_tabicl","prediction_packet.npz","59295372","0.83376")
    earlier=np.full(n,np.nan);updated=earlier.copy(); weight=earlier.copy()
    result=dict(primary_reference="59295372",secondary_reference="59260190",members=4,seed=441,clip=CLIP,folds={},
        design="Use the scored TabICL ordinary and first-center outputs unchanged. Blend its two closest expert log odds "
               "with second weight logistic(-squared-distance-gap/T), where T=training median gap/log(4) from "
               "the outcome-free Causilo geometry. Integrate using the already scored half retrieval logit multiplier.",
        pilot="Expand if pooled net against 59295372 is nonnegative and later net at least -1. "
              "Freeze only if five-fold primary net is positive, later primary nonnegative and five-fold secondary nonnegative.")
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        full=tag=="full"; k=None if full else int(tag[-1])
        t=np.arange(n) if full else np.flatnonzero((fold!=k)&~reserved)
        q=np.arange(n,len(ids)) if full else np.flatnonzero(known & (fold==k))
        prev,out,ordinary,first,second,w,temp=forecast(tag,x,y,groups,ids,t,q,base)
        if full:
            with np.load(packet) as scored:
                for key,a in (("ids",ids[q]),("ordinary",ordinary),("local",first),("parent",base[q])):
                    np.testing.assert_array_equal(scored[key],a)
            np.testing.assert_array_equal(csv.Transported,prev>=.5)
            payload=pd.DataFrame(dict(PassengerId=ids[q],Transported=out>=.5)).to_csv(index=False).encode()
            digest=hashlib.sha256(payload).hexdigest()
            duplicates=[j["submission_ref"] for f in (ROOT/"reports").glob("*/online_attempts/*.json")
                        if (j:=json.loads(f.read_text())).get("file_sha256")==digest]
            result["test"]=dict(changed_vs_59295372=int(np.sum((out>=.5)!=(prev>=.5))),
                                changed_vs_59260190=int(np.sum((out>=.5)!=(base[q]>=.5))),sha256=digest,duplicates=duplicates)
            result["status"]="unchanged_or_previously_submitted" if duplicates else "frozen"
            if not duplicates:
                freeze(ids[q],base[q],ordinary,first,second,w,out,result)
        else:
            earlier[q]=prev;updated[q]=out;weight[q]=w
            observed=np.isfinite(updated);mask=np.isin(np.arange(n),q)
            result["folds"][tag]=dict(**paired(y,base[:n],earlier,updated,mask),temperature=temp,mean_second=float(w.mean()))
            result["evaluated"]=paired(y,base[:n],earlier,updated,observed)
            result["later"]=paired(y,base[:n],earlier,updated,later)
            result["boundary"]=paired(y,base[:n],earlier,updated,observed & (weight>=.35))
            result["status"]="running"
            primary=result["evaluated"]["vs_59295372"]; late=result["later"]["vs_59295372"]
            secondary=result["evaluated"]["vs_59260190"]
            net=lambda d:d["fixed"]-d["harmed"]
            if k==0 and (net(primary)<0 or net(late)<-1):
                result["status"]="stopped_after_two_folds"
            if k==3 and (net(primary)<=0 or net(late)<0 or net(secondary)<0):
                result["status"]="finished_without_export"
            np.savez_compressed(OUT/"oof.npz",ids=ids[:n],y=y,evaluated=observed,prev=earlier,updated=updated,weight=weight)
        (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        print(tag,result["status"],result["evaluated"],flush=True)
        if result["status"]!="running":
            break


if __name__=="__main__":
    four.torch.set_num_threads(2);four.torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        run()
