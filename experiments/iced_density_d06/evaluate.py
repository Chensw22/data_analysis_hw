"""Evaluate frozen fold probabilities and audit the previous consensus cohort."""
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import roc_auc_score
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS,load_members
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256,validate_submission

OUT=ROOT/"artifacts/iced_density_d06"
REPORT=ROOT/"reports/iced_density_d06"
WEIGHT=.2


def read(tag,ids,truth,out_dir=OUT,report_dir=REPORT):
    data=out_dir/f"{tag}_calibrated.npz"
    with np.load(data) as z:
        q,s,t,cal=z["q"],z["s"],z["t"],z["cal"]
        ids4=ids.astype("U4")
        assert not np.isin(ids4[cal],ids4[s]).any() and not np.isin(ids4[t],ids4[q]).any()
        assert np.isin(cal,t).all() and np.isin(s,t).all() and len(s)==2048
        np.testing.assert_array_equal(z["ids"],ids[q])
        np.testing.assert_array_equal(z["labels"],truth[s])
        np.testing.assert_array_equal(z["protocol"],sha256(report_dir/"crossfit_protocol.json"))
        p=z["p"]
        fits=json.loads(z["calibration"].item())
        for j,f in enumerate(fits):
            e=z["energy"][j,len(cal):]
            margin=e[:,1].astype(float)-e[:,0].astype(float)
            again=expit(f["bias"]+f["slope"]*(margin-f["mean"])/f["sd"])
            np.testing.assert_array_equal(p[j],again)
        return q,p,dict(calibrations=fits,support=len(s),train=len(t),calibration=len(cal),
                        sham_changed=int((z["shuffled"]!=truth[s]).sum()),
                        seconds=float(z["seconds"]),peak_rss=int(z["kernel_peak_rss"]),packet_sha256=sha256(data))


def consensus(ids):
    from experiments.gradient_context_d06.coverage import remaining_cohort
    old,held,votes,left=remaining_cohort()
    np.testing.assert_array_equal(ids,held)
    prior=json.loads((ROOT/"reports/gradient_context_d06/coverage.json").read_text())
    assert prior==old and prior["remaining"]["all"]["wrong"]==138
    return votes,left


def run(out_dir=OUT,report_dir=REPORT):
    ids,y,ms,known,late=load_members()
    anchor=ms.mean(axis=0)
    native=np.full((2,len(y)),np.nan)
    owner=np.full(len(y),-1)
    info={}
    for k in range(5):
        q,p,info[k]=read(f"fold{k}",ids,y,out_dir,report_dir)
        assert (owner[q]==-1).all()
        owner[q]=k
        native[:,q]=p
    np.testing.assert_array_equal(np.isfinite(native).all(axis=0),known)
    rows=np.where(known)[0]
    n=native[:,rows]
    base=anchor[rows]
    mixture=(1-WEIGHT)*base+WEIGHT*n
    standard=np.isin(ids[rows],json.loads((REPORT/"results.json").read_text())["real"]["table"]["query_ids"])
    assert standard.sum()==128
    scopes={"all":np.ones(len(rows),bool),"later":late[rows],"pilot_128":standard,"excluding_pilot":~standard}
    scopes.update({f"fold{k}":owner[rows]==k for k in range(5)})
    report=dict(parents=MEMBERS,folds=info,mixture_weight=WEIGHT,comparisons={})
    for tag,h in (("real_native",n[0]),("shuffled_native",n[1]),("real_mix",mixture[0]),("shuffled_mix",mixture[1])):
        report["comparisons"][tag]={}
        for name,m in scopes.items():
            metrics=comparison(y[rows[m]],base[m],h[m])
            metrics["accuracy"]=metrics["correct_after"]/metrics["rows"]
            metrics["auc"]=float(roc_auc_score(y[rows[m]],h[m]))
            report["comparisons"][tag][name]=metrics
    historical,mask=consensus(ids[rows])
    wrong=historical!=y[rows]
    assert np.sum(mask & wrong)==138
    report["previous_consensus"]={}
    for name,h in (("real_native",n[0]),("shuffled_native",n[1]),("real_mix",mixture[0]),("shuffled_mix",mixture[1])):
        changed=mask & ((h>=.5)!=historical)
        report["previous_consensus"][name]=dict(prior_wrong=138,prior_correct=int(np.sum(mask & ~wrong)),
            correctly_dissent=int((changed&wrong).sum()),incorrectly_dissent=int((changed&~wrong).sum()),
            fixed_ids=ids[rows[changed&wrong]].tolist())
    v=report["comparisons"]["real_mix"];s=report["comparisons"]["shuffled_mix"]
    report["release_eligible"]=bool(v["all"]["net"]>0 and v["all"]["net"]>=s["all"]["net"] and v["later"]["net"]>=0)
    (report_dir/"crossfit_results.json").write_text(json.dumps(report,indent=2)+"\n")
    print({k:(v["all"]["net"],v["later"]["net"],v["excluding_pilot"]["net"]) for k,v in report["comparisons"].items()})
    print("eligible",report["release_eligible"])


def export(out_dir=OUT,report_dir=REPORT):
    report=json.loads((report_dir/"crossfit_results.json").read_text())
    assert report["release_eligible"]
    ids,y,members,known,late=load_members()
    q,p,info=read("full",ids,y,out_dir,report_dir)
    np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    base=members.mean(axis=0)[q]
    out_probs=(1-WEIGHT)*base+WEIGHT*p[0]
    name="proposal_rank_first_iced_joint_density" if out_dir==OUT else "proposal_rank_first_iced_manifest_joint_density"
    out,summary=(ROOT/folder/name for folder in ("artifacts","reports"))
    out.mkdir(exist_ok=True);summary.mkdir(exist_ok=True)
    packet=out/"prediction_packet.npz"
    np.savez_compressed(packet,ids=ids[q],base=base,real=p[0],shuffled=p[1],probs=out_probs,weight=WEIGHT)
    with np.load(packet) as z:
        rebuilt=(1-float(z["weight"]))*z["base"]+float(z["weight"])*z["real"]
        np.testing.assert_array_equal(rebuilt,out_probs)
    csv=out/"submission.csv"
    pd.DataFrame({"PassengerId":ids[q],"Transported":rebuilt>=.5}).to_csv(csv,index=False)
    manifest=validate_submission(csv,ROOT/"data/official/test.csv")
    duplicates=[]
    for f in (ROOT/"reports").glob("*/online_attempts/*.json"):
        d=json.loads(f.read_text())
        if d.get("file_sha256")==manifest["sha256"]:
            duplicates.append(d.get("submission_ref"))
    manifest.update(version=name.removeprefix("proposal_"),training_rows=len(y),support=info["support"],
                    calibration_rows=info["calibration"],parents=MEMBERS,model_sha256=sha256(packet),
                    reload_difference=0.,changed=int(((base>=.5)!=(out_probs>=.5)).sum()),identical_receipts=duplicates)
    (summary/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (summary/"selection.json").write_text(json.dumps(dict(protocol=sha256(report_dir/"crossfit_protocol.json"),
        validation=sha256(report_dir/"crossfit_results.json"),full_fit=info),indent=2)+"\n")


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--manifest",action="store_true")
    parser.add_argument("--export",action="store_true")
    args=parser.parse_args()
    out_dir=OUT/"manifest15" if args.manifest else OUT
    report_dir=REPORT/"manifest15" if args.manifest else REPORT
    if args.export:
        export(out_dir,report_dir)
    else:
        run(out_dir,report_dir)
