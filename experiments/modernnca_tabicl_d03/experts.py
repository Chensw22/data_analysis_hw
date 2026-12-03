"""Reuse the official four-view TabICL ordinary control, swapping just expert retrieval."""
import argparse
import json
import os
import resource
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"):
    os.environ[name]="2"

import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.tabicl_row_representation_d03 import run as native
from experiments.tabicl_cluster_context_d02 import four_members as four
from scored_context_incumbent import load_representation
from kaggle_workflow import sha256

OUT=ROOT/"artifacts/modernnca_tabicl_d03"
REPORT=ROOT/"reports/modernnca_tabicl_d03"


def compare(y,base,new):
    old_right,new_right=(base>=.5)==y,(new>=.5)==y
    return dict(rows=len(y),before=int(old_right.sum()),after=int(new_right.sum()),
                fixed=int((~old_right&new_right).sum()),harmed=int((old_right&~new_right).sum()))


def run(k):
    tag=f"fold{k}"
    _,y,groups,ids=four.load_manifest()
    roster,truth,parent,known,late=four.load_four_member()
    np.testing.assert_array_equal(roster,ids)
    np.testing.assert_array_equal(truth,y)
    _,_,peer,_,_=load_representation()
    weight_hash=sha256(four.WEIGHT)
    assert weight_hash=="bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"
    with np.load(OUT/f"{tag}_geometry.npz") as z:
        t,q,support,assign=z["train"],z["query"],z["support"],z["assign"]
        np.testing.assert_array_equal(ids[t],z["train_ids"])
        np.testing.assert_array_equal(ids[q],z["query_ids"])
    assert known[q].all() and not np.intersect1d(groups[t],groups[q]).size
    if k==4:
        np.testing.assert_array_equal(q,np.flatnonzero(late))
    with np.load(four.OUT/f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(q,z["query"])
        assert z["device"].item()=="cpu" and z["source_hash"].item()==sha256(four.PREVIOUS/f"{tag}_ordinary.npz")
        ordinary=z["p"]
    local=np.full(len(q),np.nan)
    old=np.full_like(local,np.nan)
    rep=np.full_like(local,np.nan)
    for c in range(6):
        query=q[assign==c]
        selected=support[c]
        assert len(np.unique(selected))==2048 and np.isin(selected,t).all()
        target=OUT/f"{tag}_cluster{c}.npz"
        if not target.exists():
            raise FileNotFoundError(f"Run the isolated --region {c} worker for fold {k} first")
        with np.load(target) as z:
            np.testing.assert_array_equal(query,z["query"])
            np.testing.assert_array_equal(selected,z["support"])
            assert z["weight_hash"].item()==weight_hash
            local[assign==c]=z["p"]
        for name,output in ((four.OUT,old),(native.OUT,rep)):
            with np.load(name/f"{tag}_cluster{c}.npz") as z:
                offset=np.searchsorted(q,z["query"])
                np.testing.assert_array_equal(q[offset],z["query"])
                assert np.isnan(output[offset]).all()
                output[offset]=z["p"]
        print(tag,c,len(query),round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2,1),"MiB peak",flush=True)
    assert all(np.isfinite(p).all() for p in (ordinary,local,old,rep))
    def replay(local):
        return native.replay(parent[q],ordinary,local,.5,1e-7)
    raw_ref,native_ref,model=replay(old),replay(rep),replay(local)
    np.testing.assert_array_equal(native_ref,peer[q])
    previous=json.loads((four.REPORT/"results.json").read_text())["folds"][tag]
    expected=compare(y[q],parent[q],raw_ref)
    assert (previous["correct_after"],previous["fixed"],previous["harmed"])==(
        expected["after"],expected["fixed"],expected["harmed"])
    info=dict(n=len(q),cluster_sizes=np.bincount(assign,minlength=6).tolist(),
              vs_59260190=compare(y[q],parent[q],model),vs_59295372=compare(y[q],raw_ref,model),
              vs_59298023=compare(y[q],native_ref,model),
              local_vs_ordinary=compare(y[q],ordinary,local),peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2)
    np.savez_compressed(OUT/f"{tag}_scores.npz",query=q,ids=ids[q],ordinary=ordinary,expert=local,
                        prediction=model,anchor=parent[q],raw_reference=raw_ref,native_reference=native_ref)
    (REPORT/f"{tag}.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info),flush=True)


def predict_region(k,c,verify=False):
    tag=f"fold{k}"
    target=OUT/f"{tag}_cluster{c}.npz"
    if target.exists() and not verify:
        return
    x,y,groups,ids=four.load_manifest()
    for col in x.select_dtypes(include=["string","object"]).columns:
        x[col]=x[col].astype(object).where(x[col].notna(),np.nan)
    with np.load(OUT/f"{tag}_geometry.npz") as z:
        selected=z["support"][c]
        query=z["query"][z["assign"]==c]
        assert np.isin(selected,z["train"]).all() and len(np.unique(selected))==2048
        assert not np.intersect1d(groups[selected],groups[query]).size
    p=np.empty(0)
    if len(query):
        model=native.estimator(4,False)
        model.fit(x.iloc[selected],y[selected])
        np.testing.assert_array_equal(model.classes_,[0,1])
        # Queries are independent given the same fitted expert. The verification
        # worker checks chunked output against the archived single-call result.
        blocks=[model.predict_proba(x.iloc[query[i:i+64]])[:,1] for i in range(0,len(query),64)]
        p=np.concatenate(blocks).astype(float)
    used=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024**2
    if verify:
        with np.load(target) as z:
            np.testing.assert_array_equal(query,z["query"])
            np.testing.assert_array_equal(selected,z["support"])
            delta=float(np.max(np.abs(p-z["p"])))
            print("chunk equivalence",delta,flush=True)
            np.testing.assert_allclose(p,z["p"],atol=2e-6,rtol=1e-6)
    else:
        tmp=target.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,support=selected,support_ids=ids[selected],query=query,query_ids=ids[query],
                            p=p,weight_hash=sha256(four.WEIGHT),peak_mib=used)
        tmp.replace(target)
    print("isolated",tag,c,len(query),round(used,1),"MiB peak",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fold",type=int,nargs="+")
    parser.add_argument("--region",type=int,choices=range(6))
    parser.add_argument("--verify",action="store_true")
    args=parser.parse_args()
    four.torch.set_num_threads(2)
    four.torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for k in args.fold:
            if args.region is None:
                run(k)
            else:
                predict_region(k,args.region,args.verify)
