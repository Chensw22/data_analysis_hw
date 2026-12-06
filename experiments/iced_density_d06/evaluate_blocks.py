"""Evaluate the prespecified overlap correction, its component forecasts and exact control."""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from blocks import DEST,STUDY,FIELDS,block_readback
from evaluate import OUT,REPORT,ROOT,MEMBERS,WEIGHT,comparison,consensus,load_members,read,sha256,validate_submission


def mixtures(predictions,anchor):
    return (1-WEIGHT)*anchor+WEIGHT*predictions


def comparison_set(y,base,new,scopes):
    result={}
    for name,m in scopes.items():
        stats=comparison(y[m],base[m],new[m])
        stats["accuracy"]=stats["correct_after"]/stats["rows"]
        stats["auc"]=float(roc_auc_score(y[m],new[m]))
        result[name]=stats
    return result


def component_agreement(y,hr,hb,joint,mask):
    hr_ok=(hr>=.5)==y
    hb_ok=(hb>=.5)==y
    joint_ok=(joint>=.5)==y
    result={}
    for name,a,b in (("both_correct",True,True),("registration_only",True,False),
                     ("bills_only",False,True),("neither",False,False)):
        q=mask&(hr_ok==a)&(hb_ok==b)
        result[name]=dict(rows=int(q.sum()),joint_correct=int(joint_ok[q].sum()))
    return result


def evaluate():
    ids,y,members,known,late=load_members()
    base=members.mean(0)
    keys=(*FIELDS,"joint","manifest15","four_variables")
    forecasts={key:np.full((2,len(y)),np.nan) for key in keys}
    assignment=np.full(len(y),-1)
    metadata={}
    for k in range(5):
        tag=f"fold{k}"
        idx,p,metadata[k]=block_readback(tag,ids,y,DEST)
        q=idx["q"]
        assert (assignment[q]==-1).all()
        assignment[q]=k
        assert len(idx["s"])==2048 and not np.isin(ids[idx["cal"]].astype("U4"),ids[idx["s"]].astype("U4")).any()
        for name,prob in p.items():
            forecasts[name][:,q]=prob
        for name,artifacts,reports in (("manifest15",OUT/"manifest15",REPORT/"manifest15"),
                                       ("four_variables",OUT,REPORT)):
            q_original,previous,_=read(tag,ids,y,artifacts,reports)
            np.testing.assert_array_equal(q_original,q)
            with np.load(artifacts/f"{tag}_calibrated.npz") as z:
                for key in ("s","t","cal","shuffled"):
                    np.testing.assert_array_equal(z[key],idx[key])
            forecasts[name][:,q]=previous
    rows=np.flatnonzero(known)
    np.testing.assert_array_equal(rows,np.flatnonzero(assignment>=0))
    for name,p in forecasts.items():
        np.testing.assert_array_equal(np.isfinite(p).all(axis=0),known)
        forecasts[name]=p[:,rows]
    truth,anchor=y[rows],base[rows]
    pilot0=np.isin(ids[rows],json.loads((REPORT/"results.json").read_text())["real"]["table"]["query_ids"])
    pilot1=np.isin(ids[rows],json.loads((STUDY/"probe.json").read_text())["query_ids"])
    assert int(pilot0.sum())==128 and int(pilot1.sum())==96
    scopes={"all":np.ones(len(rows),bool),"later":late[rows],"excluding_initial_pilot":~pilot0,
            "excluding_both_probes":~(pilot0|pilot1)}
    scopes.update({f"fold{k}":assignment[rows]==k for k in range(5)})
    prev,unchanged=consensus(ids[rows])
    wrong=prev!=truth
    assert (wrong & unchanged).sum()==138 and (~wrong & unchanged).sum()==2681
    results=dict(parents=MEMBERS,protocol_sha256=sha256(STUDY/"crossfit_protocol.json"),
                 pilot_overlap=int((pilot0&pilot1).sum()),folds=metadata,methods={},joint_vs_alternatives={},
                 component_agreement={},prior_consensus={},joint_real_vs_shuffled={})
    for i,arm in enumerate(("real","shuffled")):
        joint=forecasts["joint"][i]
        joint_mix=mixtures(joint,anchor)
        results["methods"][arm]={}
        results["joint_vs_alternatives"][arm]={}
        results["prior_consensus"][arm]={}
        for name,p in forecasts.items():
            native=p[i]
            mixed=mixtures(native,anchor)
            results["methods"][arm][name]={kind:comparison_set(truth,anchor,v,scopes)
                                          for kind,v in (("native",native),("mixture",mixed))}
            for kind,v in (("native",native),("mixture",mixed)):
                change=unchanged & ((v>=.5)!=prev)
                results["prior_consensus"][arm][f"{name}_{kind}"]=dict(prior_errors=138,prior_correct=2681,
                    fixes=int((change&wrong).sum()),harms=int((change&~wrong).sum()),
                    fixed_ids=ids[rows[change&wrong]].tolist())
            if name!="joint":
                results["joint_vs_alternatives"][arm][name]={mode:comparison_set(truth,b,h,scopes)
                    for mode,b,h in (("native",native,joint),("mixture",mixed,joint_mix))}
        results["component_agreement"][arm]={s:component_agreement(truth,forecasts["hr"][i],forecasts["hb"][i],joint,mask)
                                           for s,mask in scopes.items()}
    for name,values in (("native",forecasts["joint"]),("mixture",mixtures(forecasts["joint"],anchor))):
        results["joint_real_vs_shuffled"][name]=comparison_set(truth,values[1],values[0],scopes)
    real=results["methods"]["real"]["joint"]["mixture"]
    sham=results["methods"]["shuffled"]["joint"]["mixture"]
    results["release_eligible"]=bool(real["all"]["net"]>0 and real["all"]["net"]>=sham["all"]["net"]
                                     and real["later"]["net"]>=0)
    (STUDY/"results.json").write_text(json.dumps(results,indent=2)+"\n")
    print("real/shuffled",real["all"]["net"],sham["all"]["net"],"later",real["later"]["net"],flush=True)


def export():
    results=json.loads((STUDY/"results.json").read_text())
    assert results["release_eligible"]
    ids,y,members,_,_=load_members()
    row,forecasts,model_record=block_readback("full",ids,y,DEST)
    q=row["q"]
    np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    np.testing.assert_array_equal(row["t"],np.arange(len(y)))
    probs=forecasts["joint"]
    base=members.mean(0)[q]
    revised=mixtures(probs[0],base)
    name="proposal_rank_first_iced_overlap_density"
    folder=ROOT/"artifacts"/name
    meta=ROOT/"reports"/name
    folder.mkdir(exist_ok=True);meta.mkdir(exist_ok=True)
    packet=folder/"prediction_packet.npz"
    np.savez_compressed(packet,ids=ids[q],base=base,joint=probs,real=revised,weight=WEIGHT,
                        h=forecasts["h"],hr=forecasts["hr"],hb=forecasts["hb"])
    from blocks import combine
    with np.load(packet) as z:
        again=combine(z["h"],z["hr"],z["hb"])
        np.testing.assert_array_equal(again,z["joint"])
        rebuilt=mixtures(again[0],z["base"])
        np.testing.assert_array_equal(rebuilt,revised)
    csv=folder/"submission.csv"
    pd.DataFrame({"PassengerId":ids[q],"Transported":rebuilt>=.5}).to_csv(csv,index=False)
    manifest=validate_submission(csv,ROOT/"data/official/test.csv")
    refs=[]
    for f in (ROOT/"reports").glob("*/online_attempts/*.json"):
        rec=json.loads(f.read_text())
        if rec.get("file_sha256")==manifest["sha256"]:
            refs.append(rec.get("submission_ref"))
    manifest.update(version=name.removeprefix("proposal_"),training_rows=len(y),support_rows=len(row["s"]),
                    calibration_rows=len(row["cal"]),parents=MEMBERS,model_sha256=sha256(packet),reload_difference=0.,
                    changed=int(((base>=.5)!=(revised>=.5)).sum()),identical_receipts=refs)
    (meta/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    (meta/"selection.json").write_text(json.dumps(dict(validation_sha256=sha256(STUDY/"results.json"),
        protocol_sha256=sha256(STUDY/"crossfit_protocol.json"),full_fit=model_record),indent=2)+"\n")


if __name__=="__main__":
    if sys.argv[1:]==["--export"]:
        export()
    else:
        evaluate()
