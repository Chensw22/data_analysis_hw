"""Cross training-neighborhood restriction with actual consumer-state matching."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.special import expit,logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.catboost_single_missing_d03.run import fit,CATEGORIES,FEES
from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT=ROOT/"artifacts/regional_spend_interaction_d06"
REPORT=ROOT/"reports"/OUT.name
N=2048


def recipe(raw,ids,y,tag,paid):
    t,q=get_rows(tag)
    assert not np.isin(ids[t].astype("U4"),ids[q].astype("U4")).any()
    d,route=distances(raw,t,q)
    source=OUT.parent/"causilo_four_member_context_d02"/f"{tag}_cluster0.npz"
    if source.exists():
        with np.load(source) as z:
            np.testing.assert_array_equal(z["query"],q[route==0])
            np.testing.assert_array_equal(z["train"],np.sort(t[np.argsort(d[:,0],kind="stable")[:N]]))
    homes=raw.HomePlanet.fillna("?").astype(str).to_numpy()
    truth=paid[t]
    rng=np.random.default_rng(74189)
    cells=np.char.add(np.char.add(d.argmin(1).astype(str),y[t].astype(str)),homes[t].astype(str))
    sham=truth.copy()
    for c in np.unique(cells):
        selected=cells==c
        sham[selected]=rng.permutation(truth[selected])
        assert int(sham[selected].sum())==int(truth[selected].sum())
    assert min(np.bincount(truth.astype(int)))>=N and np.any(truth!=sham)
    global_order=np.random.default_rng(31987).permutation(len(t))
    orders=[global_order]+[np.argsort(d[:,c],kind="stable") for c in range(6)]
    supports=[]
    for order in orders:
        bank=[np.sort(t[order[:N]])]
        for flag in (truth,sham):
            for state in (False,True):
                s=t[order[flag[order]==state][:N]]
                assert len(np.unique(s))==N
                bank.append(np.sort(s))
        supports.append(bank)
    return t,q,route,np.array(supports),sham


def load_fold(tag,raw,table,y,ids,paid):
    t,q,route,supports,sham=recipe(raw,ids,y,tag,paid)
    path=OUT/f"{tag}.npz"
    signature=sha256(REPORT/"protocol.json")
    if not path.exists():
        p=np.full((2,3,len(q)),np.nan)  # global/regional; unrestricted, actual, permuted
        for i,bank in enumerate(supports):
            cohort=np.ones(len(q),bool) if i==0 else route==i-1
            if not cohort.any():
                continue
            predictions=p[int(i!=0)]
            for j,s in enumerate(bank):
                arm=(j+1)//2
                use=cohort if j==0 else cohort & (paid[q]==(j%2==0))
                if use.any():
                    assert np.isnan(predictions[arm,use]).all()
                    predictions[arm,use]=fit(table,y,s).predict_proba(table.iloc[q[use]])[:,1]
        assert np.all((p>0)&(p<1))
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,t=t,q=q,ids=ids[q],labels=y[t],supports=supports,permuted=sham,
                            route=route,state=paid[q],p=p,protocol=signature)
        tmp.replace(path)
    with np.load(path) as z:
        for key,val in (("t",t),("q",q),("ids",ids[q]),("labels",y[t]),("supports",supports),("permuted",sham),
                        ("route",route),("state",paid[q]),("protocol",signature)):
            np.testing.assert_array_equal(z[key],val)
        p=z["p"]
    return q,p,sha256(path)


def logits(p):
    return logit(np.clip(p,1e-7,1-1e-7))


def readout(p,parent):
    global_,regional=logits(p)
    additive=regional[0]+global_[1:]-global_[0]
    delta=regional[1:]-additive
    moved=expit(logits(parent)+.25*delta)
    return np.stack([expit(additive),p[1,1:]]),moved,expit(logits(parent)+.25*(global_[1]-global_[0])),expit(logits(parent)+.25*(regional[1]-regional[0]))


def assess(prefix,data,center,mask,late):
    raw,table,y,ids,paid=data
    n=len(y)
    parent=np.full(n,np.nan)
    p=np.full((2,2,n),np.nan)
    moved=np.full((2,n),np.nan)
    stand=np.full((2,n),np.nan)
    r={"files":{}}
    for k in (4,0,1,2,3):
        tag=f"{prefix}{k}"
        q,scores,r["files"][tag]=load_fold(tag,*data)
        parent[q]=references(tag,ids,y,center)["four_model"] if prefix=="alt" else center[q]
        p[:,:,q],moved[:,q],stand[0,q],stand[1,q]=readout(scores,parent[q])
        print(tag,[comparison(y[q],parent[q],v[q])["net"] for v in moved],flush=True)
    np.testing.assert_array_equal(np.isfinite(parent),mask)
    for key,m in (("overall",mask),("later",late),("paid",mask&paid[:n]),("unpaid",mask&~paid[:n])):
        r[key]={a:{"native":comparison(y[m],p[0,j,m],p[1,j,m]),"transfer":comparison(y[m],parent[m],moved[j,m])}
                for j,a in enumerate(("real","sham"))}
        r[key]["ordinary_spending_diagnostic"]=comparison(y[m],parent[m],stand[0,m])
        r[key]["within_region_diagnostic"]=comparison(y[m],parent[m],stand[1,m])
    return r


def main():
    raw,y,_,ids=load_manifest()
    order,labels,models,known,late=load_members()
    np.testing.assert_array_equal(ids,order)
    np.testing.assert_array_equal(y,labels)
    table=raw.copy()
    for c in CATEGORIES:
        table[c]=table[c].fillna("?").astype(str)
    paid=(raw[FEES].to_numpy()>0).any(1)
    data=(raw,table,y,ids,paid)
    center=models.mean(0)
    r={"protocol":sha256(REPORT/"protocol.json")}
    for prefix,mask in (("fold",known),("alt",np.ones_like(known))):
        r[prefix]=assess(prefix,data,center,mask,late)
        (REPORT/f"{prefix}.json").write_text(json.dumps(r[prefix],indent=2)+"\n")
    native=r["fold"]["overall"]["real"]["native"]
    r["candidate"]=(r["fold"]["overall"]["real"]["transfer"]["net"]>max(0,r["fold"]["overall"]["sham"]["transfer"]["net"])
                    and r["fold"]["later"]["real"]["transfer"]["net"]>=0 and r["alt"]["overall"]["real"]["transfer"]["net"]>=0
                    and (native["net"]>0 or native["after_log_loss"]<native["before_log_loss"]))
    if r["candidate"]:
        q,p,r["full"]=load_fold("full",*data)
        pairs,move,*_=readout(p,center[q])
        pred=replay(center[q],pairs[0,0],pairs[1,0],.25,1e-7)
        np.testing.assert_array_equal(pred>=.5,move[0]>=.5)
        freeze(ids[q],center[q],pairs[0,0],pairs[1,0],pred,r,version="rank_first_regional_spend_interaction",weight=.25)
    (REPORT/"results.json").write_text(json.dumps(r,indent=2)+"\n")
    print("candidate",r["candidate"],flush=True)


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
