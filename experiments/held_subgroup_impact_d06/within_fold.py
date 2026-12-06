"""Test the full subgroup-discovery procedure on disjoint in-fold bookings at scale."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.held_subgroup_impact_d06 import run as base
from experiments.held_subgroup_impact_d06.groups import dictionary,candidates,select,sham_labels
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256


def hashed(groups,salt,m):
    return np.array([int.from_bytes(hashlib.sha256((salt+s).encode()).digest()[:8],"little")%m for s in groups])


def main():
    ids,y,members,known,late=load_members(); n=len(y); center=members.mean(0)[:n]; groups=ids[:n].astype("U4")
    raw=pd.concat([pd.read_csv(ROOT/f"data/official/{p}.csv").drop(columns="Transported",errors="ignore")
                   for p in ("train","test")],ignore_index=True)
    d,a=dictionary(raw); folds=np.full(len(ids),-1)
    for k in range(5): folds[get_rows(f"fold{k}")[1]]=k
    names,all_masks=candidates(d,a,folds); masks=all_masks[:,:n]
    role=hashed(groups,"61206-w",2); bins=hashed(groups,"61206-inner",4)
    second=hashed(groups,"61206-audit",2)
    natives=base.native_risks(ids,y,known); N=np.stack(list(natives.values()))
    adjustment=np.zeros((33,n)); rule_m=np.zeros(n,bool)
    recipes={}; selected_groups=[]
    for k in range(4):
        t,q=get_rows(f"fold{k}"); discovery=q[role[q]==0]; validation=q[role[q]==1]
        assert not set(groups[validation]) & (set(groups[t])|set(groups[discovery]))
        box=masks[:,discovery]; inside=bins[discovery]
        eligible=(box.mean(1)>=.1)&(masks[:,validation].mean(1)>=.1)
        for j in range(4): eligible &= box[:,inside==j].sum(1)>=12
        active=np.flatnonzero(eligible); X=box[active]
        args=(X,inside,center[discovery],N[:,discovery]); labels=y[discovery]
        actual=None; null=[]
        for j in range(33):
            outcome=labels if j==0 else sham_labels(inside,ids[discovery],center[discovery],labels,329061+j+100*k)
            i,b,diag=select(*args,outcome)
            if i<0:
                if j==0: actual=dict(name=None)
                continue
            chosen=active[i]; subset=masks[chosen,validation]
            adjustment[j,validation[subset]]=b
            if j==0:
                rule_m[validation[subset]]=True
                actual=dict(name=str(names[chosen]),beta=b,eligible_validation_features=int(subset.sum()),**diag)
                selected_groups.append((str(names[chosen]),int(np.sign(b))))
            else:
                null.append(str(names[chosen]))
        recipes[k]=dict(actual=actual,sham_rules=null,discovery_passengers=len(discovery),
                        validation_passengers=len(validation),considered=len(active))
    lock=base.REPORT/"within_fold_discovery.json"
    lock.write_text(json.dumps(recipes,indent=2)+"\n")
    alt=base.alt_risks(ids,y); ap=alt.pop("ref")
    verify=(folds[:n]>=0)&(folds[:n]<4)&(role==1)
    def report(p,mask):
        p0=p[mask]; ass=y[mask]
        result=base.adjust(p0,adjustment[0,mask]!=0,adjustment[0,mask])
        control=np.array([((base.adjust(p0,d!=0,d)>=.5)==ass).sum()-((p0>=.5)==ass).sum()
                          for d in adjustment[1:,mask]])
        return dict(scores=base.comparison(ass,p0,result),subgroup_rows=int(rule_m[mask].sum()),
                    mean_control=float(control.mean()),null_range=[int(control.min()),int(control.max())])
    results=dict(historical=report(center,verify),independent=report(ap,verify),
                 disjoint_historical=report(center,verify&(second==0)),disjoint_independent=report(ap,verify&(second==1)),
                 folds={k:dict(historical=report(center,verify&(folds[:n]==k)),alternative=report(ap,verify&(folds[:n]==k)))
                        for k in range(4)})
    recurrence=Counter(selected_groups)
    result=dict(protocol=sha256(base.REPORT/"within_fold_protocol.json"),locked_recipes=sha256(lock),
                checks=results,recurrence=[dict(name=r[0],sign=r[1],folds=c) for r,c in recurrence.most_common()],
                stable=max(recurrence.values(),default=0)>=3)
    path=base.OUT/"within_fold_held.npz"
    np.savez_compressed(path,ids=ids[:n],y=y,verify=verify,selected=rule_m,log_odds_change=adjustment,
                        historical=center,alternate=ap,folds=folds[:n],roles=role)
    result["packet_sha256"]=sha256(path)
    (base.REPORT/"within_fold_results.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result["recurrence"],{k:(v["scores"]["net"],v["subgroup_rows"],v["mean_control"]) for k,v in results.items() if k!="folds"})
    if result["stable"]: print("Stable discovery rule requires a separate late check before any export.")


if __name__=="__main__":
    with threadpool_limits(1): main()
