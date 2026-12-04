"""Refit the published parent geometry or one four-member child expert."""
import os
from pathlib import Path
import resource
import sys

for option in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[option] = "1"
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_row_representation_d03 import run as original
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "tabicl_hierarchical_regions_d04"


def inputs(tag):
    x, y, groups, ids = original.four.load_manifest()
    for c in x.select_dtypes(include=["object", "string"]).columns:
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    parent_plan = original.OUT / f"{tag}_geometry.npz"
    with np.load(parent_plan) as z:
        train, q, anchor = z["train"], z["query"], z["anchor"]
        supports, assignment = z["support"], z["assign"]
    with np.load(original.four.PREVIOUS / f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(z["support"], anchor)
        np.testing.assert_array_equal(z["support_labels"], y[anchor])
        np.testing.assert_array_equal(z["ask"], q)
    assert np.isin(anchor, train).all() and len(anchor) == 2048
    assert not np.intersect1d(groups[q], groups[train]).size
    return x, y, ids, train, q, anchor, supports, assignment, sha256(parent_plan)


def geometry(tag):
    x,y,ids,t,q,anchor,old_support,old_assignment,source_hash = inputs(tag)
    path = OUT / f"{tag}_geometry.npz"
    if path.exists():
        with np.load(path) as z:
            assert z["source_hash"].item()==source_hash
            np.testing.assert_array_equal(z["q"],q)
        return
    encoder = original.estimator(1, "repr")
    encoder.fit(x.iloc[anchor], y[anchor])
    h = original.representations(encoder, x, np.r_[t,q])
    pca = PCA(n_components=32, svd_solver="randomized", random_state=441).fit(h[:len(t)])
    coords = pca.transform(h).astype(np.float64)
    train, ask = coords[:len(t)], coords[len(t):]
    parent = KMeans(n_clusters=6, n_init=10, random_state=441, algorithm="lloyd").fit(train)
    parent_assignment = parent.predict(ask)
    distances = parent.transform(train)
    repeated = [np.sort(t[np.argsort(distances[:,c], kind="stable")[:2048]]) for c in range(6)]
    np.testing.assert_array_equal(np.stack(repeated),old_support)
    np.testing.assert_array_equal(parent_assignment,old_assignment)
    cached = ART / "tabicl_native_4096_d03" / f"{tag}_geometry.npz"
    if cached.is_file():
        with np.load(cached) as z:
            np.testing.assert_allclose(pca.components_,z["pca"],rtol=0,atol=1e-4)
            np.testing.assert_allclose(parent.cluster_centers_,z["centers"],rtol=0,atol=1e-4)
    routed = np.full(len(q), -1, int)
    selected = np.empty((6,2,2048), int)
    sizes = np.empty((6,2),int)
    for c in range(6):
        train_mask = parent.labels_==c
        qm = parent_assignment==c
        child = KMeans(n_clusters=2,n_init=10,random_state=441,algorithm="lloyd").fit(train[train_mask])
        sizes[c] = np.bincount(child.labels_,minlength=2)
        if qm.any():
            routed[qm] = c*2+child.predict(ask[qm])
        for j,d in enumerate(child.transform(train).T):
            selected[c,j] = np.sort(t[np.argsort(d,kind="stable")[:2048]])
    assert np.min(routed)>=0 and np.all(routed//2 == old_assignment)
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, train=t, q=q, anchor=anchor, ids=ids[q], support=selected,
                        parent=parent_assignment, routes=routed, source_hash=source_hash, sizes=sizes,
                        coords=coords, native_hash=sha256(original.four.WEIGHT),
                        parent_train=parent.labels_, peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    temp.replace(path)
    print(tag,"geometry",sizes.tolist(),flush=True)


def expert(tag, idx):
    x,y,ids,t,q,anchor,parents,assign,source_hash = inputs(tag)
    with np.load(OUT / f"{tag}_geometry.npz") as z:
        assert z["source_hash"].item()==source_hash
        support=z["support"][idx//2,idx%2]
        target=q[z["routes"]==idx]
    assert len(np.unique(support))==2048 and np.isin(support,t).all()
    path=OUT/f"{tag}_child{idx}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["support_ids"],ids[support])
            np.testing.assert_array_equal(z["ids"],ids[target])
        return
    p=np.empty(0)
    if len(target):
        model=original.estimator(4,False)
        model.fit(x.iloc[support],y[support])
        np.testing.assert_array_equal(model.classes_,[0,1])
        p=model.predict_proba(x.iloc[target])[:,1].astype(float)
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    temp=path.with_suffix(".tmp.npz")
    np.savez_compressed(temp,support_ids=ids[support],ids=ids[target],q=target,p=p,members=4,seed=441,
                        peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    temp.replace(path)
    print(tag,idx,len(p),flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if sys.argv[2] == "geometry":
            geometry(sys.argv[1])
        else:
            expert(sys.argv[1],int(sys.argv[2]))
