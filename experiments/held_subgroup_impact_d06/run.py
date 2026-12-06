"""Discover one observable high-impact rule using genuine early out-of-booking forecasts."""
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.booking_graph_variation_d05.run import read as graph
from experiments.causilo_joint_4096_d05.capacity_interval import forecasts as capacity
from experiments.held_subgroup_impact_d06.groups import dictionary,candidates,select,sham_labels
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from scored_context_incumbent import ART, representation_contexts
from kaggle_workflow import sha256, validate_submission

REPORT=ROOT/"reports/held_subgroup_impact_d06"
OUT=ART/REPORT.name


def adjust(p, mask, beta):
    return np.where(mask,expit(logit(np.clip(p,1e-7,1-1e-7))+beta),p)


def biases(y,p,mask):
    return dict(rows=int(mask.sum()), observed=int(y[mask].sum()), expected=float(p[mask].sum()),
                obs_minus_expected=float((y[mask]-p[mask]).sum()))


def native_risks(ids,y,known):
    n=len(y)
    with np.load(ART/"causilo_four_member_context_d02/aligned.npz") as z:
        for key,val in (("ids",ids[:n]),("y",y),("known",known)):
            np.testing.assert_array_equal(z[key],val)
        native={"Causilo_ordinary4":z["ordinary4"],"Causilo_regional4":z["cluster4"]}
    tab=np.full((2,len(ids)),np.nan)
    for q,ordinary,regional in representation_contexts(ids,n,known):
        tab[:,q]=ordinary,regional
    native.update(TabICL_ordinary4=tab[0,:n],TabICL_regional4=tab[1,:n])
    for p in native.values():
        assert np.isfinite(p[known]).all()
    return native


def alt_risks(ids,y):
    n=len(y); names=["TabICL_regional","CatBoost_raw","Causilo_regional","CatBoost_regional"]
    panel={key:np.full(n,np.nan) for key in ["ref",*names]}
    for k in range(5):
        tag=f"alt{k}"; t,q=get_rows(tag)
        assert not np.intersect1d(ids[t].astype("U4"),ids[q].astype("U4")).size
        base=ART/"independent_booking_partition_d05"
        with np.load(base/f"fold{k}.npz") as a, np.load(base/f"fold{k}_context_reference.npz") as b:
            np.testing.assert_array_equal(a["ids"],ids[q]); np.testing.assert_array_equal(b["q"],q)
            for key,array in zip(names,[a["regional"],a["tree"],b["causal"],b["tree"]]):
                panel[key][q]=array
        panel["ref"][q]=references(tag,ids,y,np.array([]))["four_model"]
    assert all(np.isfinite(x).all() for x in panel.values())
    return panel


def today(ids,y,members,known):
    result={name:np.full(len(y),np.nan) for name in ["59421538","59426455"]}
    for k in range(5):
        t,q=get_rows(f"fold{k}")
        a,b=graph(f"fold{k}",ids,y,t,q)
        result["59421538"][q]=replay(members[0,q],a[0],b[0,0],.25,1e-7)
        ix,a,b,*_=capacity(f"fold{k}",ids,y)
        np.testing.assert_array_equal(ix,q)
        result["59426455"][q]=replay(members.mean(0)[q],a,b,.25,1e-7)
    return result


def holdout(y,p,subset,mask,beta,controls,masks):
    real=adjust(p,mask,beta)
    control=[]
    for i,b in controls:
        if i<0:
            control.append(0)
            continue
        moved=adjust(p,masks[i],b)
        control.append(int(((moved[subset]>=.5)==y[subset]).sum()-((p[subset]>=.5)==y[subset]).sum()))
    return dict(transfer=comparison(y[subset],p[subset],real[subset]), calibration=biases(y,p,subset & mask),
                null_mean_net=float(np.mean(control)),null_net=list(control),
                null_ge_real=int((np.array(control)>=comparison(y[subset],p[subset],real[subset])["net"]).sum()))


def main():
    ids,y,members,known,later=load_members()
    n=len(y); ctr=members.mean(0); root=ART/"dec02_three_action_repair_policy/design.npz"
    raw=pd.concat([pd.read_csv(ROOT/f"data/official/{p}.csv").drop(columns="Transported",errors="ignore")
                   for p in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(ids,raw.PassengerId)
    groups=ids.astype("U4"); fold=np.full(len(ids),-1)
    for k in range(5):
        t,q=get_rows(f"fold{k}"); fold[q]=k
        assert not np.intersect1d(groups[t],groups[q]).size
        if k!=4:
            assert not np.intersect1d(groups[np.flatnonzero(later)],np.r_[groups[t],groups[q]]).size
    early=(fold[:n]>=0)&(fold[:n]<4)
    np.testing.assert_array_equal(later,fold[:n]==4)
    np.testing.assert_array_equal(known,early|later)
    N=native_risks(ids,y,known)
    dictionary_,allowed=dictionary(raw)
    names,allm=candidates(dictionary_,allowed,fold)
    masks=allm[:,:n]; D=masks[:,early]; native=np.stack(list(N.values()))[:,early]
    early_args=(D,fold[:n][early],ctr[:n][early],native)
    i,b,diag=select(*early_args,y[early])
    if i<0: raise RuntimeError("No admissible observable group for this fixed dictionary.")
    selected=masks[i]; controls=[]
    for k in range(32):
        fake=sham_labels(fold[:n][early],ids[:n][early],ctr[:n][early],y[early],36921+k)
        j,beta,_=select(*early_args,fake); controls.append((j,beta))
    # Seal the early-only choice before opening validation labels or independent predictions.
    sizes=raw.PassengerId.str[:4].value_counts()
    ec=pd.Series(groups[:n][early]).value_counts()
    found=dict(protocol=sha256(REPORT/"protocol.json"),cand_count=len(names),selected_rule=str(names[i]),
               coefficient=b,early_people=int(early.sum()),early_bookings=len(ec),
               incomplete_early_bookings=int((ec!=sizes[ec.index]).sum()),late_people=int(later.sum()),
               late_bookings=len(set(groups[:n][later])),shared_early_late_bookings=0,**diag,
               null_rules=[dict(group=str(names[j]) if j>=0 else None,beta=z) for j,z in controls])
    (REPORT/"discovery.json").write_text(json.dumps(found,indent=2)+"\n")
    h=ctr[:n]; alt=alt_risks(ids,y); primary=alt.pop("ref")
    half=np.array([int.from_bytes(hashlib.sha256(("63061:"+g).encode()).digest()[:8],"little")%2 for g in groups[:n]])
    tests=[("historical",h,later),("repartitioned",primary,later),("historical_disjoint",h,later&(half==0)),
           ("repartitioned_disjoint",primary,later&(half==1))]
    verify={tag:holdout(y,p,s,selected,b,controls,masks) for tag,p,s in tests}
    hist_models={**dict(zip(MEMBERS,members[:,:n])),**today(ids,y,members,known),"59425633":h,**N}
    def details(models,mask):
        return {k:dict(**biases(y,p,mask&selected),net=comparison(y[mask],p[mask],adjust(p,selected,b)[mask])["net"])
                for k,p in models.items()}
    hist_detail=details(hist_models,later); alt_detail=details(alt,later)
    def native_count(tab,names):
        return sum(tab[k]["obs_minus_expected"]*b>0 for k in names)
    criteria=dict(full_gain_above_null=all(verify[k]["transfer"]["net"]>max(0,verify[k]["null_mean_net"])
                                      for k in ("historical","repartitioned")),
                  disjoint_positive=all(verify[k]["transfer"]["net"]>0 for k in ("historical_disjoint","repartitioned_disjoint")),
                  native_bias_retained=(native_count(hist_detail,N)>=3 and native_count(alt_detail,alt)>=3),
                  ref_bias_retained=all(verify[k]["calibration"]["obs_minus_expected"]*b>0 for k in ("historical","repartitioned")))
    result=dict(discovery=sha256(REPORT/"discovery.json"),checks=verify,early_bias=details(hist_models,early),
                historical_late_native_and_releases=hist_detail,repartitioned_late_native=alt_detail,
                full_test_group_rows=int(allm[i,n:].sum()),gates=criteria,eligible=all(criteria.values()))
    np.savez_compressed(OUT/"held.npz",ids=ids[:n],y=y,historical=h,alternative=primary,late=later,early=early,
                        selected=selected,half=half,beta=b,changed_hist=adjust(h,selected,b),changed_alt=adjust(primary,selected,b))
    if result["eligible"]:
        pred=adjust(ctr[n:],allm[i,n:],b)
        duplicate=[]
        for f in (ROOT/"reports").glob("*/online_attempts/*.json"):
            rec=json.loads(f.read_text()); src=ART/rec["run"]/"submission.csv"
            assert sha256(src)==rec["file_sha256"]
            sub=pd.read_csv(src).set_index("PassengerId").loc[ids[n:]]
            if np.array_equal(sub.Transported,pred>=.5): duplicate.append(rec["submission_ref"])
        result["duplicate"]=duplicate
        if not duplicate:
            path=OUT/"full.npz"
            np.savez_compressed(path,ids=ids[n:],parent=ctr[n:],mask=allm[i,n:],beta=b)
            with np.load(path) as z:
                np.testing.assert_array_equal(pred,adjust(z["parent"],z["mask"],z["beta"]))
            sub=OUT/"submission.csv"
            pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(sub,index=False)
            result["export"]={**validate_submission(sub,ROOT/"data/official/test.csv"),"model_sha256":sha256(path)}
    (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(names[i],b,diag,{k:(v["transfer"]["net"],v["calibration"]["rows"],v["null_mean_net"]) for k,v in verify.items()},
          criteria,flush=True)


if __name__=="__main__":
    with threadpool_limits(1): main()
