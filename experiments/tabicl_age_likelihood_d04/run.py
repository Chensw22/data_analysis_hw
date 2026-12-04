"""Assess a Bayes forecast using the likelihood of the observed integer age interval."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_crossed_region

TAG="tabicl_age_likelihood_d04"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG
VERSION="rank_first_tabicl_age_likelihood"
CLIP=1e-7
FLOOR=1e-7
WEIGHT=.5


def posterior(prior,mass):
    safe=np.maximum(mass,FLOOR)
    return expit(logit(np.clip(prior,CLIP,1-CLIP))+np.log(safe[1])-np.log(safe[0]))


def corrected(official,direct,prior,likelihood,visible):
    target=official.copy()
    p=posterior(prior,likelihood)
    target[visible]=replay(official[visible],direct,p,WEIGHT,CLIP)
    return target,p


def forecast(tag,ids,y,champion):
    sources={}
    with np.load(ART/"tabicl_cluster_context_d02"/f"{tag}_ordinary.npz") as orig:
        t,q=orig["support"],orig["ask"]
        np.testing.assert_array_equal(orig["support_ids"],ids[t])
        np.testing.assert_array_equal(orig["query_ids"],ids[q])
        np.testing.assert_array_equal(y[t],orig["support_labels"])
    manifest=pd.concat([pd.read_csv(ROOT/"data/official"/f"{part}.csv", usecols=["PassengerId","Age"]) for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(manifest.PassengerId,ids)
    age=manifest.Age.to_numpy()
    mask=np.isfinite(age[q])
    take=q[mask]
    train=t[np.isfinite(age[t])]
    assert not np.intersect1d([r[:4] for r in ids[t]],[r[:4] for r in ids[q]]).size
    cols={}
    runtime={}
    for mode in ("direct","prior","likelihood"):
        source=OUT/f"{tag}_{mode}.npz"
        if not source.exists():
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"),"-Bu",str(Path(__file__).with_name("worker.py")),tag,mode],check=True)
        with np.load(source) as z:
            for key,expected in (("support",t),("support_ids",ids[t]),("training",train),("training_ids",ids[train]),
                                 ("training_targets",y[train]),("training_age",age[train]),("allowed_query",q),
                                 ("query",take),("ids",ids[take]),("age",age[take])):
                np.testing.assert_array_equal(z[key],expected)
            assert int(z["members"])==4 and int(z["seed"])==441
            cols[mode]=list(z["columns"])
            runtime[mode]=dict(seconds=round(float(z["seconds"]),1),rss_mib=round(float(z["peak_mib"])),sha256=sha256(source))
            if mode=="likelihood":
                cdf=z["cdf"].mean(axis=1)
                mass=(cdf[:,:,2]-cdf[:,:,1])/(1-cdf[:,:,0])
                np.testing.assert_array_equal(mass,z["likelihood"])
                sources["mass"]=mass
                boundary=age[take]<=2
                np.testing.assert_array_equal(cdf[:,boundary,0],cdf[:,boundary,1])
            else:
                sources[mode]=z["p"]
    assert cols["direct"]==[c for c in cols["direct"] if c in cols["prior"] or c=="Age"]
    assert [c for c in cols["direct"] if c!="Age"]==cols["prior"]
    assert cols["likelihood"]==cols["prior"]+["HypotheticalTransport"]
    official=champion[q]
    corrected_score,post=corrected(official,sources["direct"],sources["prior"],sources["mass"],mask)
    np.testing.assert_array_equal(corrected_score[~mask],official[~mask])
    np.savez_compressed(OUT/f"{tag}_forecast.npz",ids=ids[q],q=q,active=mask,champion=official,candidate=corrected_score,
                        posterior=post,direct=sources["direct"],prior=sources["prior"],mass=sources["mass"])
    audit=dict(parent_support=len(t),training_rows=len(train),eligible=len(take),missing=len(q)-len(take),
               intervals_touching_zero=int((age[take]<=2).sum()),min_mass=float(np.min(sources["mass"])),
               probability_floor_used=int((sources["mass"]<FLOOR).sum()),runtime=runtime)
    return q,mask,sources["direct"],sources["prior"],post,corrected_score,sources["mass"],audit


def freeze(ids,official,visible,direct,prior,mass,score,report):
    name="proposal_"+VERSION
    d,doc=ART/name,ROOT/"reports"/name
    for dest in (d,doc):
        dest.mkdir(exist_ok=True)
    packet=d/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,parent=official,visible=visible,direct=direct,prior=prior,mass=mass)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids)
        restored,_=corrected(z["parent"],z["direct"],z["prior"],z["mass"],z["visible"])
    np.testing.assert_array_equal(score,restored)
    csv=d/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(csv,index=False)
    prob=d/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(prob,index=False)
    roundtrip=pd.read_csv(prob,float_precision="round_trip")
    np.testing.assert_array_equal(score,roundtrip.probability)
    np.testing.assert_array_equal(restored,roundtrip.reload_probability)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),model_sha256=sha256(packet),training_rows=8693,
                  version=VERSION,reload_difference=0,changed=int(((score>=.5)!=(official>=.5)).sum()),parent_submission_ref="59326492")
    duplicates=[r.get("submission_ref") for f in (ROOT/"reports").glob("*/online_attempts/*.json")
                if (r:=json.loads(f.read_text())).get("file_sha256")==manifest["sha256"]]
    report["previous_receipts"]=duplicates
    for dest in (d,doc):
        for key,obj in (("manifest",manifest),("selection",dict(report,version=VERSION))):
            (dest/f"{key}.json").write_text(json.dumps(obj,indent=2)+"\n")


def summaries(y,direct,prior,bayes,champ,candidate,seen):
    measured=seen & np.isfinite(bayes)
    return dict(native_bayes_vs_direct=comparison(y[measured],direct[measured],bayes[measured]),
                native_bayes_vs_no_age=comparison(y[measured],prior[measured],bayes[measured]),
                direct_vs_no_age=comparison(y[measured],prior[measured],direct[measured]),
                eligible_vs_59326492=comparison(y[measured],champ[measured],candidate[measured]),
                overall_vs_59326492=comparison(y[seen],champ[seen],candidate[seen]))


def main():
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    d,prior,b,updated=(np.full(n,np.nan) for _ in range(4))
    report=dict(reference="59326492",method="On the original uniform 2048 context, keep rows with observed integer age for every fit. Four-view direct TabICL classification uses 15 columns; the matched prior excludes Age. A four-member TabICL regressor predicts age given the same 14 columns and the binary transport hypothesis. At query time evaluate both hypotheses. Average the four raw CDFs, condition on the feasible integer-age support above -0.5, take probability between max(-0.5, age-2.5) and age+2.5, and apply the likelihood ratio to prior odds. Age contact with the lower endpoint uses the same floor CDF. No query maximum is used to bound the upper tail. Preserve the champion for missing ages. Other rows get half the log-odds contrast between posterior and direct classifier, with 1e-7 numerical clipping.",
                gate="Only continue after the two pilot folds if pooled raw Bayes accuracy exceeds direct matched classification and the downstream score gains against 59326492. Apply the same rule to five folds before fitting the full export.",folds={})
    for k in (4,0,1,2,3):
        q,mask,dp,np_,post,update,mass,audit=forecast(f"fold{k}",ids,y,champ)
        v=q[mask]
        d[v],prior[v],b[v],updated[q]=dp,np_,post,update
        local=np.zeros(n,bool);local[q]=True
        report["folds"][str(k)]=dict(**audit,**summaries(y,d,prior,b,champ[:n],updated,local))
        obs=np.isfinite(updated)
        report["combined"]=summaries(y,d,prior,b,champ[:n],updated,obs)
        if k==3:
            np.testing.assert_array_equal(obs,known)
        gain=all(report["combined"][key]["net"]>0 for key in ("native_bayes_vs_direct","overall_vs_59326492"))
        report["status"]="retired" if (k in (0,3) and not gain) else "running"
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,report["combined"]["native_bayes_vs_direct"]["net"],report["combined"]["overall_vs_59326492"]["net"],report["status"],flush=True)
        if report["status"]=="retired":
            return
    q,mask,dp,np_,post,update,mass,audit=forecast("full",ids,y,champ)
    report["status"]="frozen"
    report["full"]=audit
    freeze(ids[q],champ[q],mask,dp,np_,mass,update,report)
    (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")


if __name__=="__main__":
    REPORT.mkdir(exist_ok=True)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
