"""Train a TabICL receipt classifier using both lossless service orientations per passenger."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
import torch

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.error_coverage_d04.run import panels
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_row_representation_d03.run import estimator
from scored_context_incumbent import ART,load_crossed_region

OUT=ART/"tabicl_receipt_orientations_d04"
REPORT=ROOT/"reports"/OUT.name
FEES=np.array(["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"])
PERSONAL=np.array([0,3,4])
RETAIL=np.array([1,2])


def orientations(x):
    bills=x[FEES].to_numpy(float)
    rank=np.where(np.isfinite(bills),bills,-np.inf)
    base=x.drop(columns=FEES).reset_index(drop=True)
    views=[]
    for subset in (PERSONAL,RETAIL):
        focal=subset[np.argmax(rank[:,subset],axis=1)]
        remainder=np.where(np.arange(len(FEES))[None,:]==focal[:,None],-1,np.arange(len(FEES)))
        # The remaining service names have a fixed canonical order across both views.
        order=np.column_stack([focal,np.sort(remainder,axis=1)[:,1:]])
        np.testing.assert_array_equal(np.sort(order,axis=1),np.tile(np.arange(5),(len(x),1)))
        values=np.take_along_axis(bills,order,axis=1)
        view=base.copy()
        for j in range(len(FEES)):
            view[f"Amount{j}"]=values[:,j]
            view[f"Service{j}"]=FEES[order[:,j]]
        reconstructed=np.take_along_axis(values,order.argsort(axis=1),axis=1)
        np.testing.assert_array_equal(reconstructed,bills)
        views.append(view)
    assert np.all(views[0].Service0!=views[1].Service0)
    return pd.concat(views,ignore_index=True),np.any(bills[:,PERSONAL]>0,axis=1),np.any(bills[:,RETAIL]>0,axis=1)


def hash_view(ids):
    return np.array([hashlib.blake2b(p[:4].encode(),digest_size=1,person=b"fee-441").digest()[0] % 2 for p in ids])


def fit(path, table, ids, labels, support, ask, mode, chosen_view):
    m=len(ids)
    if mode=="paired":
        rows=np.column_stack([support,support+m]).ravel()
    else:
        rows=np.repeat(support+chosen_view[support]*m,2)
    targets=np.repeat(labels[support],2)
    np.testing.assert_array_equal(rows%m,np.repeat(support,2))
    assert len(np.unique(ids[support]))==len(support)
    if not path.exists():
        model=estimator(4,False)
        model.fit(table.iloc[rows],targets)
        np.testing.assert_array_equal(model.classes_,[0,1])
        views=[]
        for offset in (0,m):
            parts=[]
            for start in range(0,len(ask),256):
                part=ask[start:start+256]
                parts.append(model.predict_proba(table.iloc[part+offset])[:,1].astype(float))
            views.append(np.concatenate(parts))
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,ids=ids[ask],q=ask,context=rows,targets=targets,support_ids=ids[support],
                            native=views,mode=mode)
        tmp.replace(path)
    with np.load(path) as z:
        for key,v in (("ids",ids[ask]),("q",ask),("context",rows),("targets",targets),
                      ("support_ids",ids[support]),("mode",mode)):
            np.testing.assert_array_equal(z[key],v)
        native=z["native"]
    assert native.shape==(2,len(ask)) and np.isfinite(native).all() and ((native>=0)&(native<=1)).all()
    return expit(logit(np.clip(native,1e-7,1-1e-7)).mean(axis=0)),float(np.mean(abs(native[0]-native[1])))


def main():
    torch.set_num_threads(1)
    ids,y,champ,known,late=load_crossed_region()
    n=len(y)
    _,old,new=panels(ids,y,champ,known)
    votes=np.column_stack([old,*[p>=.5 for p in new.values()]])
    unanimous=np.zeros(n,bool);unanimous[known]=(votes==votes[:,:1]).all(1)
    choice=hash_view(ids)
    result=np.full((3,n),np.nan)
    report=dict(reference=59326492,folds={},
                method="For each passenger with observed positive personal spending, construct two lossless receipt tables. Promote either the largest personal service or the largest retail service to the first slot and keep every other named amount in canonical service order. Fit four-view TabICL using both orientations for every eligible ordinary-context training passenger. Control doubles one booking-hash-chosen orientation per passenger. Both fits have identical amounts, labels, row counts and test-time log-odds averaging of the two orientations. Transfer half the paired-versus-duplicated log-odds difference.",
                gate="Stop after two folds if neither native nor transferred accuracy improves. Require positive five-fold native and transferred accuracy and a nonnegative late fold or three positive folds before export.")
    for k in (4,0,1,2,3,"full"):
        tag="full" if k=="full" else f"fold{k}"
        x,truth,roster,s,q=read_rows(k)
        np.testing.assert_array_equal(truth,y)
        np.testing.assert_array_equal(roster,ids)
        table,personal,retail=orientations(x)
        support=s[personal[s]]
        mask=personal[q]
        ask=q[mask]
        p0,g0=fit(OUT/f"{tag}_duplicated.npz",table,ids,y,support,ask,"duplicated",choice)
        p1,g1=fit(OUT/f"{tag}_paired.npz",table,ids,y,support,ask,"paired",choice)
        before,after=np.full((2,len(q)),.5)
        before[mask],after[mask]=p0,p1
        score=replay(champ[q],before,after,.5,1e-7)
        if k=="full":
            report["changed_vs_59326492"]=int(((score>=.5)!=(champ[q]>=.5)).sum())
            freeze(ids[q],champ[q],before,after,score,report,version="rank_first_paired_receipt_orientations")
            return
        result[:,q]=[before,after,score]
        obs=np.isfinite(result[2])
        apply=obs&personal[:n]
        report["folds"][k]=dict(context_people=len(support),context_rows=2*len(support),queried=len(ask),
                                one_view_query_gap=g0,paired_query_gap=g1,
                                delta=comparison(y[q],champ[q],score))
        report["native"]=comparison(y[apply],result[0,apply],result[1,apply])
        for name,rows in (("all",obs),("later",late),("previous_unanimous",obs&unanimous),
                          ("personal_only",apply&~retail[:n]),("mixed",apply&retail[:n])):
            report[name]=comparison(y[rows],champ[:n][rows],result[2,rows])
        gains=[report[key]["net"] for key in ("native","all")]
        stop=k==0 and max(gains)<=0
        if k==3:
            np.testing.assert_array_equal(known,obs)
            positive=sum(v["delta"]["net"]>0 for v in report["folds"].values())
            stop=min(gains)<=0 or (report["later"]["net"]<0 and positive<3)
        report["status"]="retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,gains,report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
