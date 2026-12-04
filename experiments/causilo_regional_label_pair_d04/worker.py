"""Fit one regional Causilo context using the reversed binary target."""
import fcntl
from pathlib import Path
import resource
import sys
import time
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
ART=ROOT/"artifacts"
RELEASE=ART/"causilo_d02"
sys.path.insert(0,str(RELEASE/"packages"))
OUT=ART/"causilo_regional_label_pair_d04"


def fit(tag,c):
    import torch
    from threadpoolctl import threadpool_limits
    from causilo import CausiloClassifier
    from causilo.v1_5.data.dataset import PreparedDataset
    from experiments.lightpfn_d02.run import load_manifest
    from kaggle_workflow import sha256
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x,y,groups,ids=load_manifest()
    file=f"{tag}_cluster{c}.npz"
    original=ART/"causilo_four_member_context_d02"/file
    eight=ART/"causilo_eight_context_members_d03"/file
    with np.load(original) as s,np.load(eight) as e:
        t,q=s["train"],s["query"]
        assert len(t)==len(np.unique(t))==2048 and np.all(t<len(y))
        np.testing.assert_array_equal(e["q"],q)
        np.testing.assert_array_equal(ids[q],e["ids"])
        assert str(e["source_sha256"])==sha256(original)
        reference=e["p"]
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        if tag=="full":
            assert (q>=len(y)).all()
        else:
            k=int(tag.removeprefix("fold"))
            assert not z["reserved"][t].any() and (z["folds"][0,t]!=k).all() and (z["folds"][0,q]==k).all()
    assert not np.intersect1d(groups[t],groups[q]).size
    with np.load(ART/"causilo_region_second_seed_d04/batch_check.npz") as verify:
        assert verify["max_difference"]<=5e-6 and verify["member_batch"]==2
    start=time.monotonic()
    p=np.empty(len(q),np.float32)
    with threadpool_limits(2),patch("causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE",2):
        if len(q):
            model=CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors",device="cpu",n_estimators=8,
                                    random_state=441,max_context=2048,use_kv_cache=True)
            model.fit(x.iloc[t],1-y[t])
            np.testing.assert_array_equal(model.classes_,[0,1])
            reverse=model._engine.state.dataset
            first=PreparedDataset.prepare(x.iloc[t],y[t],task="classification",n_estimators=8,random_state=441)
            np.testing.assert_array_equal(reverse.columns.order,first.columns.order)
            np.testing.assert_array_equal(reverse.ensemble.feature_views,first.ensemble.feature_views)
            np.testing.assert_array_equal(reverse.ensemble.feature_signs,first.ensemble.feature_signs)
            np.testing.assert_array_equal(reverse.ensemble.class_permutations,first.ensemble.class_permutations)
            np.testing.assert_array_equal(reverse.targets,1-first.targets)
            assert len(reverse.ensemble.feature_views)==8
            for raw,rev in zip(first.training_table().values,reverse.training_table().values,strict=True):
                np.testing.assert_array_equal(raw,rev)
            del first
            for b in np.array_split(np.arange(len(q)),(len(q)+63)//64):
                both=model.predict_proba(x.iloc[q[b]])
                np.testing.assert_allclose(both.sum(axis=1),1.,atol=2e-6,rtol=0)
                p[b]=both[:,0]
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    seconds=time.monotonic()-start
    temp=(OUT/file).with_suffix(".tmp.npz")
    np.savez_compressed(temp,support=t,support_ids=ids[t],query=q,query_ids=ids[q],labels=y[t],
                        reference_sha=sha256(eight),p=p,seed=441,clip=1e-7,features_equal=True,
                        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20,
                        max_difference=float(np.max(np.abs(p-reference),initial=0)),seconds=seconds)
    temp.replace(OUT/file)
    print(tag,c,len(q),round(seconds,1),flush=True)


if __name__=="__main__":
    tag,c=sys.argv[1],int(sys.argv[2])
    OUT.mkdir(exist_ok=True)
    with (ART/"causilo_regional_fit.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not (OUT/f"{tag}_cluster{c}.npz").exists():
            fit(tag,c)
