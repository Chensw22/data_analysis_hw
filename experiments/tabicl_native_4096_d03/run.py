"""Double actual TabICL member context while preserving the scored native-representation geometry."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_row_representation_d03 import run as native
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import metrics,replay
from scored_context_incumbent import load_four_member,verified_packet
from kaggle_workflow import sha256,validate_submission

ART=native.ART
OUT=ART/"tabicl_native_4096_d03"
REPORT=ROOT/"reports/tabicl_native_4096_d03"
VERSION="rank_first_tabicl_native_4096"
SMALL=2048
WIDE=4096


def geometry(tag,x,y,t,q):
    frozen=native.OUT/f"{tag}_geometry.npz"
    with np.load(frozen) as z:
        np.testing.assert_array_equal(z["train"],t)
        np.testing.assert_array_equal(z["query"],q)
        anchor,assignment,top=(z[v] for v in ("anchor","assign","support"))
    path=OUT/f"{tag}_geometry.npz"
    if path.exists():
        with np.load(path) as z:
            assert z["source_sha"].item()==sha256(frozen)
            np.testing.assert_array_equal(z["routing"],assignment)
            ranking=z["ranked"]
    else:
        encoder=native.estimator(1,"repr")
        encoder.fit(x.iloc[anchor],y[anchor])
        h=native.representations(encoder,x,np.r_[t,q])
        # These same train-only fits produced the scored supports. The original
        # packet omitted centers and distances, so verify all top rows and routes.
        pc=PCA(n_components=32,svd_solver="randomized",random_state=441).fit(h[:len(t)])
        transformed=pc.transform(h).astype(np.float64)
        km=KMeans(n_clusters=6,n_init=10,random_state=441,algorithm="lloyd").fit(transformed[:len(t)])
        distances=km.transform(transformed[:len(t)])
        ranking=np.stack([t[np.argsort(distances[:,c],kind="stable")[:WIDE]] for c in range(6)])
        np.testing.assert_array_equal(assignment,km.predict(transformed[len(t):]))
        np.testing.assert_array_equal(top,np.sort(ranking[:,:SMALL],axis=1))
        np.savez_compressed(path,ranked=ranking,routing=assignment,anchor=anchor,query=q,train=t,centers=km.cluster_centers_,
                            pca=pc.components_,pca_mean=pc.mean_,source_sha=sha256(frozen))
    np.testing.assert_array_equal(top,np.sort(ranking[:,:SMALL],axis=1))
    assert ranking.shape==(6,WIDE)
    # Condition on the already selected uniform support and draw uniformly from
    # the complement. This creates a nested uniform 4096-row draw without replacement.
    pool=np.setdiff1d(t,anchor)
    rng=np.random.default_rng(np.random.SeedSequence(441,spawn_key=(1,)))
    ordinary=np.sort(np.r_[anchor,rng.choice(pool,WIDE-SMALL,replace=False)])
    return ordinary,np.sort(ranking,axis=1),assignment


def predict(tag,x,y,ids,groups,train,query):
    path=OUT/f"{tag}.npz"
    assert len(train)==WIDE and np.array_equal(train,np.unique(train))
    assert not np.intersect1d(groups[train],groups[query]).size
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["support"],train)
            np.testing.assert_array_equal(z["query"],query)
            np.testing.assert_array_equal(z["ids"],ids[query])
            if len(query):
                np.testing.assert_array_equal(z["member_support_lengths"],np.full(4,WIDE))
            return z["p"]
    p=np.empty(0);lengths=[]
    if len(query):
        model=native.estimator(4,False)
        model.fit(x.iloc[train],y[train])
        assert model.n_samples_in_==WIDE
        def count(module,args,kwargs):
            features=kwargs["X"]; labels=kwargs["y_train"]
            assert labels.ndim==2 and labels.shape[1]==WIDE
            assert features.shape[:2]==(labels.shape[0],WIDE+len(query))
            lengths.extend([labels.shape[1]]*labels.shape[0])
        hook=model.model_.register_forward_pre_hook(count,with_kwargs=True)
        try:
            p=model.predict_proba(x.iloc[query])[:,1].astype(float)
        finally:
            hook.remove()
        np.testing.assert_array_equal(lengths,np.full(4,WIDE))
        assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    tmp=path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp,support=train,query=query,ids=ids[query],p=p,member_support_lengths=lengths)
    tmp.replace(path)
    print(tag,len(query),"verified",lengths,flush=True)
    return p


def freeze(ids,base,ordinary,local,score,report):
    folder="proposal_"+VERSION; dest=ART/folder;doc=ROOT/"reports"/folder
    dest.mkdir(exist_ok=True);doc.mkdir(exist_ok=True)
    packet=dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,parent=base,ordinary=ordinary,local=local,weight=.5,clip=1e-7)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        restored=replay(z["parent"],z["ordinary"],z["local"],z["weight"].item(),z["clip"].item())
    np.testing.assert_array_equal(restored,score)
    csv=dest/"submission.csv";prob=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(prob,index=False)
    reloaded=pd.read_csv(prob,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(reloaded.probability,score);np.testing.assert_array_equal(reloaded.reload_probability,score)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=8693,
                  changed=report["test"]["changed_vs_59298023"],parent_submission_ref="59298023",
                  model_sha256=sha256(packet),reload_difference=0)
    for d in (dest,doc):
        for name,obj in (("manifest",manifest),("selection",dict(version=VERSION,**report))):
            (d/f"{name}.json").write_text(json.dumps(obj,indent=2)+"\n")


def run():
    OUT.mkdir(exist_ok=True);REPORT.mkdir(exist_ok=True)
    x,y,g,ids=native.four.load_manifest()
    rid,labels,parent,known,later=load_four_member()
    np.testing.assert_array_equal(ids,rid);np.testing.assert_array_equal(y,labels)
    assert sha256(native.four.WEIGHT)=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    for col in x.select_dtypes(include=["string","object"]).columns:
        x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    n=len(y); rows0=np.arange(n)
    packet,csv=verified_packet("proposal_rank_first_tabicl_row_representation","prediction_packet.npz","59298023","0.83376")
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold,reserved=z["folds"][0,:n],z["reserved"][:n]
    oof=np.full((n,6),np.nan)
    result=dict(reference="59298023",base="59260190",members=4,seed=441,threads=2,folds={},
        method="Preserve original encoder anchor, PCA/KMeans recipe and matched routing. Verify original top 2048 for all centers. "
               "Both ordinary and local four-member predictors see 4096 rows per actual forward pass. Half the new local-minus-ordinary "
               "log-odds difference is applied to 59260190. Compared with 59298023 this automatically subtracts its original 2048 local-minus-ordinary increment.",
        pilot="Expand unless pooled net vs 59298023 is negative and later nonpositive, or pooled net is -5 or worse. "
              "Freeze on positive five-fold net vs original, nonnegative later net and nonnegative five-fold net vs 59260190.")
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        full=tag=="full"; k=None if full else int(tag[-1])
        t=rows0 if full else np.flatnonzero(~reserved & (fold!=k))
        q=np.arange(n,len(ids)) if full else np.flatnonzero(known & (fold==k))
        assert not np.intersect1d(g[t],g[q]).size
        ordinary,local,assign=geometry(tag,x,y,t,q)
        print(tag,"frozen geometry verified",flush=True)
        with np.load(native.four.OUT/f"{tag}_ordinary.npz") as z:
            np.testing.assert_array_equal(z["query"],q)
            o2=z["p"]
        o4=predict(tag+"_ordinary",x,y,ids,g,ordinary,q)
        l2=np.full(len(q),np.nan); l4=l2.copy()
        for c in range(6):
            mask=assign==c
            with np.load(native.OUT/f"{tag}_cluster{c}.npz") as z:
                np.testing.assert_array_equal(z["query"],q[mask])
                assert np.isin(z["support"],local[c]).all()
                l2[mask]=z["p"]
            l4[mask]=predict(f"{tag}_cluster{c}",x,y,ids,g,local[c],q[mask])
        assert np.isfinite(l2).all() and np.isfinite(l4).all()
        narrow=replay(parent[q],o2,l2,.5,1e-7);wide=replay(parent[q],o4,l4,.5,1e-7)
        if full:
            with np.load(packet) as z:
                for key,arr in (("ids",ids[q]),("parent",parent[q]),("ordinary",o2),("local",l2)):
                    np.testing.assert_array_equal(z[key],arr)
            np.testing.assert_array_equal(csv.Transported,narrow>=.5)
            payload=pd.DataFrame(dict(PassengerId=ids[q],Transported=wide>=.5)).to_csv(index=False).encode()
            digest=hashlib.sha256(payload).hexdigest()
            repeats=[j["submission_ref"] for f in (ROOT/"reports").glob("*/online_attempts/*.json")
                     if (j:=json.loads(f.read_text())).get("file_sha256")==digest]
            result["test"]=dict(sha256=digest,changed_vs_59298023=int(np.sum((narrow>=.5)!=(wide>=.5))),
                                changed_vs_59260190=int(np.sum((parent[q]>=.5)!=(wide>=.5))),duplicate_refs=repeats)
            result["status"]="duplicate" if repeats else "frozen"
            if not repeats:freeze(ids[q],parent[q],o4,l4,wide,result)
        else:
            oof[q]=np.column_stack([o2,o4,l2,l4,narrow,wide])
            covered=np.isfinite(oof[:,5])
            methods={"vs_59298023":(oof[:,4],oof[:,5]),"vs_59260190":(parent[:n],oof[:,5]),
                     "ordinary_4096_vs_2048":(oof[:,0],oof[:,1]),"regional_4096_vs_2048":(oof[:,2],oof[:,3])}
            for key,mask in (("evaluated",covered),("later",later),("current",np.isin(rows0,q))):
                entry={m:metrics(y,a,b,mask) for m,(a,b) in methods.items()}
                if key=="current":result["folds"][tag]=entry
                else:result[key]=entry
            np.savez_compressed(OUT/"aligned.npz",ids=ids[:n],known=known,later=later,evaluated=covered,
                                scores=oof,columns=["ordinary2048","ordinary4096","local2048","local4096","59298023","wide"])
            result["status"]="running"
            net=lambda m:m["fixed"]-m["harmed"]
            total=net(result["evaluated"]["vs_59298023"]);late=net(result["later"]["vs_59298023"])
            if k==0 and ((total<0 and late<=0) or total<=-5):
                result["status"]="stopped_after_two_folds"
            if k==3 and (total<=0 or late<0 or net(result["evaluated"]["vs_59260190"])<0):
                result["status"]="finished_without_export"
        (REPORT/"results.json").write_text(json.dumps(result,indent=2)+"\n")
        print(tag,result["status"],result["evaluated"],flush=True)
        if result["status"]!="running":break


if __name__=="__main__":
    native.four.torch.set_num_threads(2);native.four.torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        run()
