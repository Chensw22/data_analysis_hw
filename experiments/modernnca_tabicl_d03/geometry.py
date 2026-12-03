"""Fit ModernNCA only on eligible bookings, then retrieve support in its embedding space."""
import argparse
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.modernnca_d03 import run as nca

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

OUT = ROOT / "artifacts/modernnca_tabicl_d03"


@torch.inference_mode()
def encode(model, data):
    result = []
    for x in data.split(128):
        numeric = model.num_embeddings(x[:, :model.d_num]).flatten(1)
        v = model.encoder(torch.cat((numeric, x[:, model.d_num:]), dim=1))
        if model.n_blocks:
            v = model.post_encoder(v)
        result.append(v)
    return torch.cat(result)


def run(k):
    x, y, groups, ids = nca.load_manifest()
    with np.load(nca.ART / "dec02_three_action_repair_policy" / f"reserved-raw-80971_{k}_references.npz") as z:
        t, allq = z["train"], z["query"]
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(y[t], z["y_train"])
    with np.load(nca.ART / "tabicl_four_view_d03" / f"fold{k}_ordinary.npz") as z:
        q = z["query"]
    assert np.isin(q, allq).all() and not np.intersect1d(groups[t], groups[q]).size
    path = OUT / f"fold{k}_geometry.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(t,z["train"])
            np.testing.assert_array_equal(q,z["query"])
        return
    features, query_x, numeric = nca.features(x,t,q)
    labels = torch.tensor(y[t], dtype=torch.long)
    model = nca.train_model(features, labels, numeric)
    h, hq = encode(model,features), encode(model,query_x)
    assert h.shape == (len(t),128) and hq.shape == (len(q),128)
    score = nca.neighbor_predict(h,hq,labels)
    source = nca.OUT / f"fold{k}.npz"
    if source.exists():
        with np.load(source) as z:
            np.testing.assert_array_equal(t,z["train"])
            np.testing.assert_array_equal(q,z["query"])
            np.testing.assert_allclose(score,z["native"], atol=1e-6, rtol=1e-6)
    clustering = KMeans(n_clusters=6,n_init=10,random_state=441,algorithm="lloyd").fit(h.numpy().astype(np.float64))
    d = clustering.transform(h.numpy().astype(np.float64))
    support = np.stack([np.sort(t[np.argsort(d[:,i],kind="stable")[:2048]]) for i in range(6)])
    assign = clustering.predict(hq.numpy().astype(np.float64))
    np.savez_compressed(path,train=t,query=q,train_ids=ids[t],query_ids=ids[q],train_embedding=h.numpy(),
                        query_embedding=hq.numpy(),centers=clustering.cluster_centers_,assign=assign,
                        support=support,native=score,source_revision=nca.REV)
    print(k,"train/query",len(t),len(q),"cluster sizes",np.bincount(assign,minlength=6),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("fold",type=int,nargs="+")
    args=parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for k in args.fold:
            run(k)
