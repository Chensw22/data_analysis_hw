"""Evaluate the joint reporting process for the five observed-zero charges of reported sleepers."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members, MEMBERS
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import FEES,get_rows
from kaggle_workflow import sha256

OUT=ROOT/"artifacts/sleeper_recording_process_d06"
REPORT=ROOT/"reports"/OUT.name
PROTOCOL=REPORT/"protocol.json"
PATTERNS=np.arange(32)
BITS=(PATTERNS[:,None]>>np.arange(5))&1


def random_bookings(groups, state, seed):
    rng=np.random.default_rng(seed)
    cells={}
    for g in np.unique(groups):
        rows=np.flatnonzero(groups==g)
        cells.setdefault(tuple(state[rows]),[]).append(rows)
    donor=np.arange(len(groups))
    for blocks in cells.values():
        if len(blocks)>1:
            seq=rng.permutation(len(blocks))
            for a,b in zip(seq,np.roll(seq,1),strict=True):
                donor[blocks[a]]=blocks[b]
    np.testing.assert_array_equal(np.sort(donor),np.arange(len(groups)))
    np.testing.assert_array_equal(state[donor],state)
    return donor


def recording(train_mask, labels, train_state, ask_state, ask_mask):
    rates=(BITS[train_mask].sum(0)+.5)/(len(train_mask)+1.)
    prior=np.where(BITS,rates,1-rates).prod(1)
    global_mass=(np.bincount(train_mask,minlength=32)+32*prior)/(len(train_mask)+32)
    answers=np.empty((3,len(ask_mask)))
    for g in np.unique(ask_state):
        t=train_state==g
        q=ask_state==g
        mass=(np.bincount(train_mask[t],minlength=32)+64*global_mass)/(t.sum()+64)
        answers[0,q]=mass[ask_mask[q]]
        for y in (0,1):
            allowed=t&(labels==y)
            p=(np.bincount(train_mask[allowed],minlength=32)+128*mass)/(allowed.sum()+128)
            np.testing.assert_allclose(p.sum(),1,atol=1e-12,rtol=0)
            answers[1+y,q]=p[ask_mask[q]]
    assert (answers>0).all() and (answers<=1).all()
    return answers


def adjust(p,delta,multiplier):
    return expit(logit(np.clip(p,1e-7,1-1e-7))+multiplier*delta)


def forecast(tag,x,y,ids,group,subset,state,pattern,member):
    t,q=get_rows(tag)
    assert not np.intersect1d(group[t],group[q]).size
    s=t[subset[t]]
    ok=subset[q]
    ask=q[ok]
    learner=CatBoostClassifier(**dict(SETTINGS,thread_count=1))
    learner.fit(x.iloc[s], y[s],cat_features=[c for c in CATEGORIES if c in x])
    native=learner.predict_proba(x.iloc[ask],thread_count=1)[:,1]
    donor=random_bookings(group[s],state[s],61471+int(tag[-1]))
    observed=recording(pattern[s],y[s],state[s],state[ask],pattern[ask])
    null=recording(pattern[s][donor],y[s],state[s],state[ask],pattern[ask])
    np.testing.assert_array_equal(observed[0],null[0])
    nll=-np.log(np.stack([observed[0],observed[1+y[ask],np.arange(len(ask))],null[1+y[ask],np.arange(len(ask))]]))
    delta=np.log(np.stack([observed[2]/observed[1],null[2]/null[1]]))
    anchor=member[q] if tag.startswith("fold") else references(tag,ids,y,member)["four_model"]
    shifted=np.tile(anchor,(3,1))
    shifted[1:,ok]=adjust(anchor[ok],delta,.25)
    direct=np.vstack([native,adjust(native,delta,1.)])
    np.testing.assert_array_equal(shifted[:,~ok],np.broadcast_to(anchor[~ok],(3,(~ok).sum())))
    path=OUT/f"{tag}.npz"
    with path.with_suffix(".tmp.npz").open("wb") as f:
        np.savez_compressed(f,t=t,q=q,s=s,ask=ask,ids=ids[q],labels=y[s],eligible=ok,mask=pattern[ask],
                            masses=np.stack([observed,null]),nll=nll,delta=delta,native=direct,transfer=shifted,
                            protocol=sha256(PROTOCOL))
    path.with_suffix(".tmp.npz").replace(path)
    return {"q":q,"ok":ok,"nll":nll,"native":direct,"transfer":shifted,"moved":int((donor!=np.arange(len(s))).sum()),
            "support":len(s),"path":str(path.relative_to(ROOT)),"sha256":sha256(path)}


def scores(batches,y,selected):
    q=np.concatenate([z["q"] for z in batches]);assert len(q)==len(np.unique(q))
    ok=np.concatenate([z["ok"] for z in batches]); nq=q[ok]
    which=selected[q]; scoped=selected[nq]
    if not which.any() or not scoped.any():
        return {"rows":int(which.sum()),"eligible":int(scoped.sum())}
    all_p=np.column_stack([z["transfer"] for z in batches])[:,which]
    native=np.column_stack([z["native"] for z in batches])[:,scoped]
    nll=np.column_stack([z["nll"] for z in batches])[:,scoped]
    return {"rows":int(which.sum()),"eligible":int(scoped.sum()),
            "mask_nll":dict(zip(("outcome_blind","real","sham"),nll.mean(1).tolist(),strict=True)),
            "mask_nll_sum":nll.sum(1).tolist(),
            "native":{k:comparison(y[nq[scoped]],native[0],p) for k,p in zip(("real","sham"),native[1:],strict=True)},
            "transfer":{k:comparison(y[q[which]],all_p[0],p) for k,p in zip(("real","sham"),all_p[1:],strict=True)}}


def audit_frozen_cohort(batches, ids, y, known, masks):
    from experiments.gradient_context_d06.coverage import remaining_cohort
    from experiments.native_family_coverage_d06.run import read_fold, ICED, FAMILIES
    _, held, vote, frozen=remaining_cohort()
    rows=np.flatnonzero(known);np.testing.assert_array_equal(held,ids[rows])
    retained=json.loads((ICED/"retired_weights_d06.json").read_text())["retained_prediction_files"]
    keep=frozen.copy()
    for k in range(5):
        _,q,p=read_fold(f"fold{k}",ids,y,{},retained)
        pos=np.searchsorted(rows,q)
        disagreement=np.logical_or.reduce([(p[name]>=.5)!=vote[pos] for members in FAMILIES.values() for name in members])
        keep[pos]&=~disagreement
    assert (keep & (vote!=y[rows])).sum()==89 and (keep & (vote==y[rows])).sum()==1889
    result={}
    for group,selection in [("before_new_family",frozen),("after_new_family",keep)]:
        eligible=np.zeros(len(ids),bool); eligible[rows]=selection
        wrong=np.zeros(len(ids),bool); wrong[rows]=vote!=y[rows]
        section={}
        for name in ("all","earth_complete_zero","solo_earth_complete_zero","mixed_solo"):
            m=masks[name]&eligible
            counts={"old_wrong":int(np.sum(m&wrong)),"old_correct":int(np.sum(m&~wrong)),
                    "native_new_correct_vote":0,"native_new_wrong_vote":0,"sham_native_new_correct_vote":0,
                    "sham_native_new_wrong_vote":0,"mask_blind_native_new_correct_vote":0,"mask_blind_native_new_wrong_vote":0,
                    "real_correct_vote_beyond_both_controls":0,"transfer_fixes":0,"transfer_harms":0}
            for batch in batches:
                q=batch["q"]; ok=batch["ok"]; ask=q[ok]
                for arm,prefix in [(0,"mask_blind_"),(1,""),(2,"sham_")]:
                    dissent=(batch["native"][arm]>=.5)!=vote[np.searchsorted(rows,ask)]
                    counts[prefix+"native_new_correct_vote"]+=int((m[ask]&wrong[ask]&dissent).sum())
                    counts[prefix+"native_new_wrong_vote"]+=int((m[ask]&~wrong[ask]&dissent).sum())
                votes=(batch["native"]>=.5)==y[ask]
                counts["real_correct_vote_beyond_both_controls"]+=int((m[ask]&wrong[ask]&votes[1]&~votes[0]&~votes[2]).sum())
                parent,new=(batch["transfer"][:2]>=.5)==y[q]
                counts["transfer_fixes"]+=int((m[q]&~parent&new).sum())
                counts["transfer_harms"]+=int((m[q]&parent&~new).sum())
            section[name]=counts
        result[group]=section
    return result


def main():
    x,y,group,ids=load_manifest()
    mids,labels,members,known,later=load_members()
    np.testing.assert_array_equal(ids,mids);np.testing.assert_array_equal(y,labels)
    fees=x[FEES].to_numpy(float)
    asleep=x.CryoSleep.eq("True").fillna(False).to_numpy(bool)
    subset=asleep & ~((fees>0).any(1))
    labelled=asleep[:len(y)]; observed=fees[:len(y)][labelled]
    assert labelled.sum()==3037 and np.isfinite(observed).sum()==14824 and (observed>0).sum()==0
    mask=(~np.isfinite(fees)).astype(int)@(2**np.arange(5))
    solo=x.BookingSize.to_numpy()==1
    planet=x.HomePlanet.fillna("?").to_numpy(str)
    state=np.unique(planet,return_inverse=True)[1]*2+solo.astype(int)
    complete=np.isfinite(fees).all(1)
    mixed=complete & (fees[:,[0,3,4]].sum(1)>0) & (fees[:,[1,2]].sum(1)>0)
    all_rows=np.ones(len(ids),bool)
    earth_zero=(planet=="Earth")&subset&complete
    masks={"all":all_rows,"sleepers":subset,"complete_zero":subset&complete,"partial_zero":subset&~complete,
           "earth_complete_zero":earth_zero,"solo_earth_complete_zero":earth_zero&solo,"mixed_solo":mixed&solo}
    for c in CATEGORIES: x[c]=x[c].fillna("__MISSING__").astype(str)
    x[[*FEES,"TotalPaid"]]=0.
    result={"protocol_sha256":sha256(PROTOCOL),"parents":MEMBERS,"structural_zero_check":{
        "reported_sleepers":int(labelled.sum()),"observed_cells":int(np.isfinite(observed).sum()),
        "unobserved_cells":int(np.isnan(observed).sum()),"nonzero_observed_cells":int((observed>0).sum())},
        "folds":{},"assignments":{}}
    for prefix in ("fold","alt"):
        batches=[]
        for k in range(5):
            tag=f"{prefix}{k}"
            v=forecast(tag,x,y,ids,group,subset,state,mask,members.mean(0))
            batches.append(v)
            result["folds"][tag]={**scores([v],y,all_rows),**{key:v[key] for key in ("support","moved","path","sha256")}}
        q=np.concatenate([z["q"] for z in batches])
        np.testing.assert_array_equal(np.sort(q),np.flatnonzero(known) if prefix=="fold" else np.arange(len(y)))
        entries={name:scores(batches,y,m) for name,m in masks.items()}
        late=np.zeros(len(ids),bool);late[:len(y)]=later[:len(y)]
        entries["later_same_passengers"]=scores(batches,y,late)
        base=entries["all"]; n=base["mask_nll"]; tr=base["transfer"]
        entries["passes"]=n["real"]<min(n["sham"],n["outcome_blind"]) and tr["real"]["net"]>max(0,tr["sham"]["net"]) and entries["later_same_passengers"]["transfer"]["real"]["net"]>=0
        result["assignments"][prefix]=entries
        print(prefix,base["mask_nll"],base["transfer"],flush=True)
        if prefix=="fold": result["historical_error_audit"]=audit_frozen_cohort(batches,ids,y,known,masks)
    (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    with threadpool_limits(1): main()
