"""Test planet/sleep conditional fare mid-distributions against equally wide global fare ranks."""
import hashlib
import json
from pathlib import Path
import resource
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tababax_probe_d03 import run as probe
import numpy as np
import pandas as pd
from tababax import TabAbaxClassifier
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import load_representation

TAG="tababax_fare_ecdf_d03"
OUT=ROOT/"artifacts"/TAG
REPORT=ROOT/"reports"/TAG
PRIOR="proposal_rank_first_tababax_eight_delta"
VERSION="rank_first_tababax_conditional_fare_ranks"
FEES=["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]


def midrank(v,refs,self_included):
    low=np.searchsorted(refs,v,side="left")
    high=np.searchsorted(refs,v,side="right")
    correction=self_included.astype(float)
    return ((low+high-correction)*.5)/(len(refs)-correction)


def build(x,pool,rows):
    population=np.zeros(len(x),bool)
    population[pool]=True
    keys=x[["HomePlanet","CryoSleep"]]
    assigned={tuple(key):np.array(ix,dtype=int) for key,ix in keys.groupby(["HomePlanet","CryoSleep"],dropna=True).indices.items()}
    conditional,global_rank=(x.iloc[rows].copy() for _ in range(2))
    fallback={}
    for col in FEES:
        values=x[col].to_numpy(dtype=float)
        assert not (values<0).any()
        positive=values>0
        global_ref=np.sort(values[population & positive])
        eligible=positive[rows]
        glob=values[rows].copy()
        glob[eligible]=midrank(glob[eligible],global_ref,population[rows[eligible]])
        local=glob.copy()
        has_local=np.zeros(len(rows),bool)
        for members in assigned.values():
            refs=np.sort(values[members[population[members] & positive[members]]])
            if not len(refs):
                continue
            ix=np.flatnonzero(np.isin(rows,members)&eligible)
            ix=ix[len(refs)>population[rows[ix]].astype(int)]
            local[ix]=midrank(values[rows[ix]],refs,population[rows[ix]])
            has_local[ix]=True
        fallback[col]=int((eligible&~has_local).sum())
        for data,rank in ((global_rank,glob),(conditional,local)):
            assert np.all(rank[values[rows]==0]==0)
            np.testing.assert_array_equal(np.isnan(rank),np.isnan(values[rows]))
            assert np.all((rank[eligible]>=0)&(rank[eligible]<=1))
            # Same order and feature names in each arm.
            data[col+"_positive_midrank"]=rank
        # Numerically check both forms against the brute-force mid-distribution on train and held rows.
        for j in np.flatnonzero(eligible)[::max(1,int(eligible.sum())//17)]:
            r=rows[j]
            allowed=population & positive & (np.arange(len(x))!=r)
            same=allowed & (x.HomePlanet==x.HomePlanet.iloc[r]).to_numpy() & (x.CryoSleep==x.CryoSleep.iloc[r]).to_numpy()
            for mask,rank in ((allowed,glob),(same if same.any() else allowed,local)):
                v=values[mask]
                expect=((v<values[r]).sum()+.5*(v==values[r]).sum())/len(v)
                np.testing.assert_allclose(rank[j],expect,atol=1e-14)
    return global_rank,conditional,fallback


def infer(name,frame,support,query,y,ids,pool,k):
    f=OUT/f"{k}_{name}.npz"
    if not f.exists():
        model=TabAbaxClassifier(model_path=probe.ART/"classifier.ckpt",context_subsample=False,n_estimators=8,
                                device="cpu",n_jobs=1,batch_size=1,random_state=441,use_amp=False,
                                use_fa3=False,allow_auto_download=False)
        model.fit(frame.iloc[:len(support)],y[support])
        assert model.n_samples_in_==2048
        np.testing.assert_array_equal(model.classes_,[0,1])
        p=model.predict_proba(frame.iloc[len(support):])[:,1].astype(float)
        assert np.isfinite(p).all()
        np.savez_compressed(f,support=support,pool=pool,query=query,query_ids=ids[query],p=p,
                            peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    with np.load(f) as z:
        for key,a in (("support",support),("pool",pool),("query",query),("query_ids",ids[query])):
            np.testing.assert_array_equal(z[key],a)
        return z["p"]


def freeze(ids,base,a,b,score,report):
    name="proposal_"+VERSION
    dest,signed=ROOT/"artifacts"/name,ROOT/"reports"/name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet=dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,base=base,global_rank=a,conditional_rank=b,weight=.5,clip=.001)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        restored=replay(z["base"],z["global_rank"],z["conditional_rank"],z["weight"].item(),z["clip"].item())
    np.testing.assert_array_equal(score,restored)
    prob=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(prob,index=False)
    rr=pd.read_csv(prob,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(rr.probability,score)
    np.testing.assert_array_equal(rr.reload_probability,restored)
    csv=dest/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(csv,index=False)
    np.testing.assert_array_equal(pd.read_csv(csv).Transported,score>=.5)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),training_rows=8693,version=VERSION,
                  parent_proposal=PRIOR,changed=int(((base>=.5)!=(score>=.5)).sum()),model_sha256=sha256(packet),
                  reload_difference=0)
    for folder in (dest,signed):
        for key,data in (("manifest",manifest),("selection",dict(version=VERSION,**report))):
            (folder/f"{key}.json").write_text(json.dumps(data,indent=2)+"\n")


def main():
    ids,y,parent,known,later=load_representation()
    n=len(y)
    source=ROOT/"artifacts"/PRIOR
    packet=source/"prediction_packet.npz"
    assert sha256(packet)==json.loads((source/"manifest.json").read_text())["model_sha256"]
    assert sha256(probe.ART/"classifier.ckpt")==json.loads((probe.REPORT/"release.json").read_text())["classification"]["sha256"]
    with np.load(ROOT/"artifacts/dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold,res=z["folds"][0,:n],z["reserved"][:n]
    stored={a:np.full(n,np.nan) for a in ("native","global","cond","prior","new")}
    report=dict(base=PRIOR,base_packet_sha256=sha256(packet),seed=441,member_count=8,weight=.5,clip=.001,
                design="Add the midpoint of the positive empirical distribution for each service, conditioning on "
                       "HomePlanet and CryoSleep. Use all eligible outer-train passengers as references and exclude "
                       "the row itself for support ranks. Zero remains zero, missing remains missing, and absent "
                       "groups or no eligible positive peer use the global positive distribution. The matched "
                       "control appends global positive ranks to the same fifteen inputs. Same ordinary 2048 support.",
                folds={})
    for k in (4,0,1,2,3,"full"):
        tag=f"fold{k}" if k!="full" else "full"
        x,labels,roster,s,q=probe.read_rows(k)
        np.testing.assert_array_equal(ids,roster)
        np.testing.assert_array_equal(y,labels)
        pool=np.arange(n) if k=="full" else np.flatnonzero((fold!=k)&~res)
        assert np.isin(s,pool).all()
        assert not {a[:4] for a in ids[pool]} & {a[:4] for a in ids[q]}
        frames=build(x,pool,np.r_[s,q])
        a,b=[infer(name,frame,s,q,y,ids,pool,k) for name,frame in zip(("global","conditional"),frames[:2],strict=True)]
        path=probe.ART/f"{tag}_tababax_8.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(z["support"],s)
            np.testing.assert_array_equal(z["query_ids"],ids[q])
            native=z["p"]
        with np.load(ROOT/"artifacts/tabicl_eight_view_d03"/f"{tag}_ordinary.npz") as z:
            np.testing.assert_array_equal(z["query"],q)
            old=replay(parent[q],z["p"],native,.5,.001)
        candidate=replay(old,a,b,.5,.001)
        if k=="full":
            with np.load(packet) as z:
                np.testing.assert_array_equal(z["ids"],ids[q])
                np.testing.assert_array_equal(z["tababax8"],native)
                np.testing.assert_array_equal(old,replay(z["parent"],z["tabicl8"],z["tababax8"],.5,.001))
            np.testing.assert_array_equal(pd.read_csv(source/"submission.csv").Transported,old>=.5)
            csv=pd.DataFrame(dict(PassengerId=ids[q],Transported=candidate>=.5)).to_csv(index=False)
            digest=hashlib.sha256(csv.encode()).hexdigest()
            receipts=[json.loads(f.read_text()) for f in (ROOT/"reports").glob("*/online_attempts/*.json")]
            dup=[r["submission_ref"] for r in receipts if r.get("file_sha256")==digest and r.get("submission_ref")]
            changed=int(((old>=.5)!=(candidate>=.5)).sum())
            report["test"]=dict(changed=changed,duplicate_refs=dup)
            if changed and not dup:
                freeze(ids[q],old,a,b,candidate,report)
        else:
            for name,v in (("native",native),("global",a),("cond",b),("prior",old),("new",candidate)):
                stored[name][q]=v
            def summarize(mask):
                def compare(l,r):return probe.paired(y[mask],stored[l][mask],stored[r][mask])
                return dict(global_vs_native=compare("native","global"),conditional_vs_native=compare("native","cond"),
                            conditional_vs_global=compare("global","cond"),candidate_vs_frozen=compare("prior","new"))
            report["folds"][tag]=dict(**summarize(np.isin(np.arange(n),q)),pool=len(pool),fallback_rows=frames[2])
            report["all"]=summarize(np.isfinite(stored["new"]))
            report["later"]=summarize(later)
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,report.get("test",report["all"]["candidate_vs_frozen"]),flush=True)
        if k==0 and all(report["folds"][f"fold{j}"]["candidate_vs_frozen"]["net"]<0 for j in (4,0)):
            break
        if k==3:
            np.testing.assert_array_equal(np.isfinite(stored["new"]),known)
            if report["all"]["candidate_vs_frozen"]["net"]<=0:break


if __name__=="__main__":
    probe.torch.set_num_threads(1)
    probe.torch.set_num_interop_threads(1)
    with probe.threadpool_limits(1):
        main()
