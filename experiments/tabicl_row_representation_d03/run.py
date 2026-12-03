"""Retrieve context using TabICL's native row interaction output before target injection."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_cluster_context_d02 import four_members as four
from experiments.tabicl_cluster_context_d02.eight_members import paired
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import load_four_member,verified_packet

ART=ROOT/"artifacts"
TAG="tabicl_row_representation_d03"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG
VERSION="rank_first_tabicl_row_representation"


def estimator(members, cache):
    return four.TabICLClassifier(n_estimators=members,model_path=four.WEIGHT,checkpoint_version=four.WEIGHT.name,
                                 allow_auto_download=False,device="cpu",batch_size=1,random_state=441,n_jobs=1,
                                 kv_cache=cache,use_amp=False,use_fa3=False)


def representations(model,x,rows):
    chunks=[]
    def capture(module,args,result):
        assert result.ndim==3 and result.shape[0]==1
        chunks.append(result[0].detach().float().cpu().numpy().copy())
    hook=model.model_.row_interactor.register_forward_hook(capture)
    try:
        for i in range(0,len(rows),480):
            model.predict_proba(x.iloc[rows[i:i+480]])
    finally:
        hook.remove()
    out=np.concatenate(chunks,axis=0)
    assert len(out)==len(rows) and np.isfinite(out).all()
    return out


def design(tag,x,y,groups,train,query):
    source=four.PREVIOUS/f"{tag}_ordinary.npz"
    path=OUT/f"{tag}_geometry.npz"
    with np.load(source) as z:
        anchor=z["support"]
        np.testing.assert_array_equal(z["ask"],query)
        np.testing.assert_array_equal(z["support_labels"],y[anchor])
    assert np.isin(anchor,train).all() and not np.intersect1d(groups[train],groups[query]).size
    if not path.exists():
        encoder=estimator(1,"repr")
        encoder.fit(x.iloc[anchor],y[anchor])
        assert len(encoder.model_kv_cache_)==1
        # Feed every row through the query path, including the rows that fitted the encoder.
        # The stored training row_repr already contains the row's target embedding.
        rows=np.r_[train,query]
        h=representations(encoder,x,rows)
        check=np.linspace(len(rows)-1,0,31,dtype=int)
        probe=representations(encoder,x,rows[check])
        np.testing.assert_allclose(probe,h[check],atol=3e-4,rtol=1e-4)
        pc=PCA(n_components=32,svd_solver="randomized",random_state=441).fit(h[:len(train)])
        z=pc.transform(h).astype(np.float64)
        cluster=KMeans(n_clusters=6,n_init=10,random_state=441,algorithm="lloyd").fit(z[:len(train)])
        d=cluster.transform(z[:len(train)])
        support=np.stack([np.sort(train[np.argsort(d[:,c],kind="stable")[:2048]]) for c in range(6)])
        np.savez_compressed(path,train=train,query=query,anchor=anchor,support=support,
                            assign=cluster.predict(z[len(train):]),dimension=h.shape[1],
                            pca_variance=pc.explained_variance_ratio_.sum(),
                            target_aware_column_encoder=bool(encoder.model_.col_embedder.target_aware),
                            native_repeat_error=np.abs(probe-h[check]).max())
    with np.load(path) as g:
        for key,v in (("train",train),("query",query),("anchor",anchor)):
            np.testing.assert_array_equal(g[key],v)
        return g["support"],g["assign"],dict(dimension=int(g["dimension"]),pca_variance=float(g["pca_variance"]),
                    query_path_repeat_max=float(g["native_repeat_error"]),anchor_rows=len(anchor),
                    column_target_aware=bool(g["target_aware_column_encoder"]))


def forecast(tag,x,y,groups,ids,train,query,parent):
    selections,routing,checks=design(tag,x,y,groups,train,query)
    with np.load(four.OUT/f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["query"],query)
        ordinary=z["p"]
    old,new=np.full(len(query),np.nan),np.full(len(query),np.nan)
    overlap=np.zeros(len(query))
    for c in range(6):
        q=query[routing==c]
        train_c=selections[c]
        assert len(np.unique(train_c))==2048 and np.isin(train_c,train).all()
        file=OUT/f"{tag}_cluster{c}.npz"
        if not file.exists():
            score=np.array([],dtype=float)
            if len(q):
                model=estimator(4,False)
                model.fit(x.iloc[train_c],y[train_c])
                score=model.predict_proba(x.iloc[q])[:,1].astype(float)
            np.savez_compressed(file,support=train_c,query=q,p=score)
        with np.load(file) as z:
            np.testing.assert_array_equal(train_c,z["support"])
            np.testing.assert_array_equal(q,z["query"])
            new[routing==c]=z["p"]
        with np.load(four.OUT/f"{tag}_cluster{c}.npz") as z, np.load(four.PREVIOUS/f"{tag}_cluster{c}.npz") as original:
            old_q=z["query"]
            np.testing.assert_array_equal(old_q,original["ask"])
            old_indices=np.searchsorted(query,old_q)
            np.testing.assert_array_equal(query[old_indices],old_q)
            old[old_indices]=z["p"]
            counts=[len(np.intersect1d(s,original["support"])) for s in selections]
            overlap[old_indices]=np.take(counts,routing[old_indices])
    assert np.isfinite(old).all() and np.isfinite(new).all() and (overlap<=2048).all()
    checks["average_support_overlap_of_2048"]=float(overlap.mean())
    checks["regional_query_counts"]=np.bincount(routing,minlength=6).tolist()
    prev=replay(parent[query],ordinary,old,.5,1e-7)
    score=replay(parent[query],ordinary,new,.5,1e-7)
    return prev,score,ordinary,old,new,checks


def freeze(ids,parent,ordinary,local,score,evidence):
    name="proposal_"+VERSION
    dest,signed=ART/name,ROOT/"reports"/name
    for folder in (dest,signed):
        folder.mkdir(exist_ok=True)
    packet=dest/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids,parent=parent,ordinary=ordinary,local=local,weight=.5,clip=1e-7)
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        restored=replay(z["parent"],z["ordinary"],z["local"],z["weight"].item(),z["clip"].item())
    np.testing.assert_array_equal(restored,score)
    csv=dest/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(csv,index=False)
    prob=dest/"test_probabilities.csv"
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(prob,index=False)
    rr=pd.read_csv(prob,converters={"probability":float,"reload_probability":float})
    np.testing.assert_array_equal(rr.probability,score)
    np.testing.assert_array_equal(rr.reload_probability,score)
    np.testing.assert_array_equal(pd.read_csv(csv).Transported,score>=.5)
    manifest=dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=8693,
                  parent_submission_ref="59260190",changed=evidence["test"]["vs_59260190"],model_sha256=sha256(packet),
                  reload_difference=0)
    for folder in (dest,signed):
        for key,value in (("manifest",manifest),("selection",dict(version=VERSION,**evidence))):
            (folder/f"{key}.json").write_text(json.dumps(value,indent=2)+"\n")


def main():
    x,y,groups,ids=four.load_manifest()
    rid,truth,parent,known,late=load_four_member()
    np.testing.assert_array_equal(ids,rid)
    np.testing.assert_array_equal(y,truth)
    n=len(y)
    packet,csv=verified_packet("proposal_rank_first_four_view_tabicl","prediction_packet.npz","59295372","0.83376")
    assert sha256(four.WEIGHT)=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    for col in x.select_dtypes(include=["string","object"]).columns:
        x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(ids,z["ids"])
        fold,reserved=z["folds"][0,:n],z["reserved"][:n]
    previous,new=np.full(n,np.nan),np.full(n,np.nan)
    report=dict(reference="59295372",source_packet_sha256=sha256(packet),folds={},
                design="Use the identical ordinary 2048-row support to fit one frozen TabICL row encoder "
                       "per outer fold. Extract every support candidate and query as an unlabelled query at "
                       "the row interactor output, before direct classification target injection. Train-only "
                       "PCA32 followed by six-center KMeans; select 2048 nearest training rows per expert. "
                       "Use identical four-view predictors and transfer half the expert-minus-ordinary log odds.")
    for tag in ("fold4","fold0","fold1","fold2","fold3","full"):
        k=None if tag=="full" else int(tag[-1])
        train=np.arange(n) if k is None else np.flatnonzero((fold!=k)&~reserved)
        query=np.arange(n,len(ids)) if k is None else np.flatnonzero(known&(fold==k))
        prev,score,ordinary,old,local,checks=forecast(tag,x,y,groups,ids,train,query,parent)
        if k is None:
            with np.load(packet) as z:
                np.testing.assert_array_equal(ordinary,z["ordinary"])
                np.testing.assert_array_equal(old,z["local"])
            np.testing.assert_array_equal(csv.Transported,prev>=.5)
            raw_csv=pd.DataFrame(dict(PassengerId=ids[n:],Transported=score>=.5)).to_csv(index=False)
            digest=hashlib.sha256(raw_csv.encode()).hexdigest()
            receipts=[json.loads(f.read_text()) for f in (ROOT/"reports").glob("*/online_attempts/*.json")]
            duplicate=[r["submission_ref"] for r in receipts if r.get("file_sha256")==digest and r.get("submission_ref")]
            report["test"]=dict(**checks,vs_59295372=int(((score>=.5)!=(prev>=.5)).sum()),
                                vs_59260190=int(((score>=.5)!=(parent[n:]>=.5)).sum()),duplicate_refs=duplicate)
            if not duplicate:
                freeze(ids[n:],parent[n:],ordinary,local,score,report)
        else:
            previous[query],new[query]=prev,score
            report["folds"][tag]=dict(**checks,**paired(y,parent[:n],previous,new,np.isin(np.arange(n),query)))
            used=np.isfinite(new)
            report["evaluated"]=paired(y,parent[:n],previous,new,used)
            report["later"]=paired(y,parent[:n],previous,new,late)
        print(tag,report.get("test",report["evaluated"]),flush=True)
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        v=report["evaluated"]["vs_59295372"]
        if k==0 and v["harmed"]-v["fixed"]>=9:
            break
        if k==3 and v["fixed"]<=v["harmed"]:
            break


if __name__=="__main__":
    four.torch.set_num_threads(2)
    four.torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        main()
