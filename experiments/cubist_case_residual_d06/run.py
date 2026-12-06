"""Predict the honest tree residual using actual Cubist rule committees and case neighbors."""
from datetime import datetime,timezone
from pathlib import Path
import gc
import json
import sys
import tempfile
import zipfile

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members,MEMBERS
from experiments.causilo_full_control_d03.run import comparison
from experiments.frozen_export_inventory_d06.audit import inventory,decisions
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import FEES,get_rows,teacher
from experiments.replicated_exclusion_d05.run import states
from kaggle_workflow import sha256,validate_submission

REPORT=ROOT/"reports/cubist_case_residual_d06"
OUT=ROOT/"artifacts"/REPORT.name
PROTOCOL=REPORT/"protocol.json"
WHEEL=OUT/"cubist-1.2.2-cp312-cp312-macosx_11_0_arm64.whl"
H=77137
VERSION="rank_first_cubist_case_residual"


def features(x,g):
    f=x.copy()
    original=x[FEES].to_numpy(dtype=float)
    personal=original[:,[0,3,4]];retail=original[:,[1,2]]
    f["PersonalLog"]=np.log1p(personal.sum(1));f["RetailLog"]=np.log1p(retail.sum(1))
    f["LogContrast"]=f.PersonalLog-f.RetailLog
    f["PersonalUsed"]=(personal>0).sum(1);f["RetailUsed"]=(retail>0).sum(1)
    f["VisibleSpent"]=(original>0).any(1).astype(float)
    f["RecordedSleep"]=x.CryoSleep.eq("True").fillna(False).astype(float)
    f["ObservedLogTotal"]=np.log1p(x.TotalPaid)
    denom=f.BookingSize.to_numpy()-1
    for c in ["VisibleSpent","RecordedSleep","ObservedLogTotal"]:
        value=f[c].to_numpy(float); observed=np.isfinite(value)
        group_sum=pd.Series(np.where(observed,value,0.)).groupby(g).transform('sum').to_numpy()
        count=pd.Series(observed.astype(int)).groupby(g).transform('sum').to_numpy()-observed
        f["Others"+c]=(group_sum-np.where(observed,value,0))/np.maximum(count,1)
        f.loc[(denom==0)|(count==0),"Others"+c]=np.nan
    f=f.drop(columns=["VisibleSpent","RecordedSleep","ObservedLogTotal"])
    for c in ["Age","CabinNumber","TotalPaid",*FEES]:
        f[c+"Missing"]=f[c].isna().astype(float)
    for c in [*FEES,"TotalPaid"]:f[c]=np.log1p(f[c])
    cats=["HomePlanet","CryoSleep","Destination","VIP","Deck","Side"]
    for c in cats:f[c]=f[c].astype("string").fillna("Missing")
    return pd.get_dummies(f,columns=cats,dtype=float).astype(float)


def fit_half(x,y,rows,queries,random_state):
    from cubist import Cubist
    model=Cubist(n_rules=75,n_committees=3,neighbors=9,auto=False,unbiased=False,extrapolation=0.,random_state=random_state)
    model.fit(x.iloc[rows],y)
    p=model.predict(x.iloc[queries]);assert np.isfinite(p).all()
    spots=np.linspace(0,len(queries)-1,min(len(queries),9),dtype=int)
    check=model.predict(x.iloc[queries[spots]])
    np.testing.assert_allclose(p[spots],check,atol=1e-6,rtol=0)
    return p


def rows_for(tag,y,ids):
    t,q=get_rows(tag)
    assert not np.intersect1d(ids[t].astype("U4"),ids[q].astype("U4")).size
    if tag=="full":
        np.testing.assert_array_equal(t,np.arange(len(y)))
        np.testing.assert_array_equal(q,np.arange(len(y),len(ids)))
    return t,q


def run_fold(tag,frame,y,ids,g,state):
    t,q=rows_for(tag,y,ids)
    old,src=teacher(tag,ids,t,q)
    assert old.shape==(len(t)+len(q),) and np.isfinite(old).all()
    dest=OUT/f"{tag}.npz"
    if dest.is_file():
        with np.load(dest) as z:
            for k,v in (("t",t),("q",q),("ids",ids[q]),("labels",y[t]),("teacher_hashes",src),
                        ("prior",old[len(t):]),("protocol",sha256(PROTOCOL))):
                np.testing.assert_array_equal(z[k],v)
            return q,z["prior"],z["p"]
    tr=old[:len(t)];query_p=old[len(t):]
    bank=np.random.default_rng(H).permutation(np.unique(g[t]))
    half=np.isin(g[t],bank[:len(bank)//2])
    assert not np.intersect1d(g[t[half]],g[t[~half]]).size
    p=np.empty((2,2,len(q)))
    x=frame.copy();x["HonestTreeLogOdds"]=np.nan
    x.iloc[np.r_[t,q],-1]=logit(np.clip(old,1e-7,1-1e-7))
    for k,b in enumerate((half,~half)):
        r=t[b];u=y[r]-tr[b]
        tier=np.searchsorted(np.quantile(tr[b],np.arange(1,10)/10),tr[b])
        cells=pd.DataFrame({"p":tier,"state":state[r]})
        perm=np.arange(len(r));rng=np.random.default_rng(77190+k)
        for group in cells.groupby(["state","p"],sort=True).indices.values():
            idx=rng.permutation(group);perm[idx]=np.roll(idx,1)
        np.testing.assert_array_equal(cells.to_numpy(),cells.iloc[perm].to_numpy())
        for j,target in enumerate((u,u[perm])):
            p[j,k]=fit_half(x,target,r,q,441+k)
            gc.collect()
    with dest.with_suffix('.tmp.npz').open('wb') as f:
        np.savez_compressed(f,t=t,q=q,ids=ids[q],labels=y[t],half=half,teacher_hashes=src,prior=query_p,
                            p=p,protocol=sha256(PROTOCOL))
    dest.with_suffix('.tmp.npz').replace(dest)
    print(tag, len(t), len(q),flush=True)
    return q,query_p,p


def readout(base,prior,p):
    teacher_p=prior.clip(.01,.99)
    shared=np.where((p[:,0]*p[:,1])>0,np.sign(p[:,0])*np.minimum(abs(p[:,0]),abs(p[:,1])),0.)
    predicted=(teacher_p+shared).clip(.01,.99)
    delta=(logit(predicted)-logit(teacher_p)).clip(-1.5,1.5)
    updated=expit(logit(base.clip(1e-7,1-1e-7))+.25*delta)
    return np.vstack([base,updated,teacher_p,predicted]),delta


def metrics(scores,truth):
    return {name:comparison(truth,scores[i],scores[j]) for name,i,j in
            [("transfer",0,1),("transfer_sham",0,2),("native",3,4),("native_sham",3,5)]}


def main():
    from experiments.frozen_export_inventory_d06.audit import decisions
    x,y,g,ids=load_manifest();mids,labels,members,known,late=load_members()
    np.testing.assert_array_equal(mids,ids);np.testing.assert_array_equal(labels,y)
    frame=features(x,g);anchor=members.mean(0);state=states(ids)
    result={"protocol":sha256(PROTOCOL),"parents":MEMBERS,"folds":{},"assignments":{}}
    for prefix in ("fold","alt"):
        rows=[];pred=[]
        for k in (4,0,1,2,3):
            tag=f"{prefix}{k}";q,prior,p=run_fold(tag,frame,y,ids,g,state)
            base=anchor[q] if prefix=="fold" else references(tag,ids,y,anchor)["four_model"]
            a,d=readout(base,prior,p);rows.append(q);pred.append(a)
            result["folds"][tag]={"scores":metrics(a,y[q]),"sha256":sha256(OUT/f"{tag}.npz"),
                                  "agree_nonzero_by_arm":(d!=0).sum(1).tolist()}
        q=np.concatenate(rows);sv=np.column_stack(pred)
        np.testing.assert_array_equal(np.sort(q),np.flatnonzero(known) if prefix=="fold" else np.arange(len(y)))
        result["assignments"][prefix]={"overall":metrics(sv,y[q]),"later":metrics(sv[:,late[q]],y[q[late[q]]])}
        (REPORT/"validation.json").write_text(json.dumps(result,indent=2)+"\n")
        print(prefix,result["assignments"][prefix]["overall"]["transfer"],flush=True)
    q,prior,p=run_fold("full",frame,y,ids,g,state);values,delta=readout(anchor[q],prior,p);score=values[1]
    path=OUT/"full.npz"
    with np.load(path) as z:
        a,b=z["p"][0]
        common=np.sign(a)*np.minimum(np.abs(a),np.abs(b));common[np.sign(a)!=np.sign(b)]=0.
        odds=lambda v:v/(1-v)
        ref=z["prior"].clip(.01,.99)
        ratio=odds((ref+common).clip(.01,.99))/odds(ref)
        o=odds(anchor[q])*np.clip(ratio,np.exp(-1.5),np.exp(1.5))**.25
        restored=o/(1+o)
        np.testing.assert_allclose(restored,score,rtol=0,atol=3e-15)
        np.testing.assert_array_equal(restored>=.5,score>=.5)
    csv=OUT/"full_replay.csv"
    pd.DataFrame({"PassengerId":ids[q],"Transported":score>=.5}).to_csv(csv,index=False)
    manifest=validate_submission(csv,ROOT/"data/official/test.csv")
    label=decisions(csv,ids[q])
    import hashlib
    stats,official=inventory(ids[q],datetime.now(timezone.utc))
    existing=sorted([f.parent.name for f in (ROOT/'artifacts').glob('proposal_*/submission.csv')
                     if np.array_equal(decisions(f,ids[q]),label)])
    h=hashlib.sha256(label.tobytes()).hexdigest();refs=official.get(h,[])
    hist,alt=(result["assignments"][pre]["overall"] for pre in ("fold","alt"))
    decision=(hist["transfer"]["net"]>0 and hist["transfer"]["net"]>=hist["transfer_sham"]["net"]) or (
        hist["transfer"]["net"]>=0 and alt["transfer"]["net"]>max(0,alt["transfer_sham"]["net"])
        and hist["transfer"]["after_log_loss"]<=hist["transfer"]["before_log_loss"])
    keep=bool(decision and not refs and not existing)
    result["export"]={"validated":manifest,"max_replay_error":float(abs(restored-score).max()),"on_reference_changed":int(((score>=.5)!=(anchor[q]>=.5)).sum()),
                      "prior_proposals_matched":existing,"matching_official_receipts":refs,"official_receipts_checked":stats["complete_local_receipts"],
                      "unique_prior_label_vectors":stats["receipt_label_vectors"],"full_model_sha256":sha256(path),"suggested_online":keep}
    if keep:
        from experiments.causilo_regional_background_d04.run import freeze
        # replay() transfers a difference in log odds. Zero maps to 0.5, new maps to sigmoid(delta).
        v=expit(logit(anchor[q].clip(1e-7,1-1e-7))+.25*logit(expit(delta[0])))
        np.testing.assert_allclose(v,score,atol=1e-15)
        np.testing.assert_array_equal(v>=.5,score>=.5)
        freeze(ids[q],anchor[q],np.full(len(q),.5),expit(delta[0]),v,result,version=VERSION,weight=.25)
    (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n");print(result["export"],flush=True)


if __name__=="__main__":
    assert sha256(WHEEL)==json.loads(PROTOCOL.read_text())["sha256"]
    with tempfile.TemporaryDirectory() as store,threadpool_limits(1):
        with zipfile.ZipFile(WHEEL) as package:package.extractall(store)
        sys.path.insert(0,store)
        main()
