"""Group-disjoint ModernNCA using the author's pinned model and numerical embedding."""
import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[name] = "2"

import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.preprocessing import OneHotEncoder, QuantileTransformer
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = ART / "modernnca_d03"
REV = "14869a7cce0e749f5240725e31ce2a3ef209e0a0"
SRC = OUT / REV
sys.path[:0] = [str(ROOT), str(SRC)]
from TALENT.model.models.modernNCA import ModernNCA
from experiments.lightpfn_d02.run import load_manifest
from scored_context_incumbent import load_four_member, load_representation

SEED, EPOCHS, BATCH = 441, 24, 512
CONFIG = json.loads((SRC / "TALENT/configs/default/modernNCA.json").read_text())["modernNCA"]


def peak_mib():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2), 1)


def check_memory():
    used = peak_mib()
    if used >= 1024:
        raise MemoryError(f"Observed {used} MiB, stop before another update")
    return used


def features(frame, train, query):
    numeric = frame.select_dtypes("number").columns
    categories = frame.columns.difference(numeric, sort=False)
    all_rows = np.r_[train, query]
    raw = frame[numeric].iloc[all_rows].astype("float64")
    raw = raw.fillna(raw.iloc[:len(train)].median())
    scale = QuantileTransformer(n_quantiles=min(1000, len(train)), output_distribution="normal",
                                random_state=SEED)
    scale.fit(raw.iloc[:len(train)])
    cat = frame[categories].iloc[all_rows].fillna("__missing__").astype(str)
    one_hot = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
    one_hot.fit(cat.iloc[:len(train)])
    arr = np.column_stack((scale.transform(raw), one_hot.transform(cat))).astype(np.float32)
    assert np.isfinite(arr).all()
    return torch.from_numpy(arr[:len(train)]), torch.from_numpy(arr[len(train):]), len(numeric)


def train_model(x, y, numeric):
    start = time.monotonic()
    torch.manual_seed(SEED)
    model = ModernNCA(d_in=x.shape[1], d_num=numeric, d_out=2, **CONFIG["model"]).float()
    opt = torch.optim.AdamW(model.parameters(), **CONFIG["training"])
    for epoch in range(1, EPOCHS + 1):
        losses = []
        for batch in torch.randperm(len(x)).split(BATCH):
            available = torch.ones(len(x), dtype=torch.bool)
            available[batch] = False
            opt.zero_grad(set_to_none=True)
            pred = model(x[batch], y[batch], x[available], y[available], True)
            loss = F.nll_loss(pred, y[batch])
            loss.backward()
            opt.step()
            losses.append(loss.item())
            used = check_memory()
        if epoch == 1 or epoch % 4 == 0:
            print(f"epoch={epoch} nll={np.mean(losses):.4f} peak={used} elapsed={time.monotonic()-start:.1f}", flush=True)
    return model.eval()


@torch.inference_mode()
def neighbor_predict(train, query, labels, model=None):
    if model is not None:
        def encode(rows):
            pieces = []
            for batch in rows.split(128):
                nums = model.num_embeddings(batch[:, :model.d_num]).flatten(1)
                emb = model.encoder(torch.cat((nums, batch[:, model.d_num:]), dim=1))
                if model.n_blocks:
                    emb = model.post_encoder(emb)
                pieces.append(emb)
            return torch.cat(pieces)
        train, query = encode(train), encode(query)
    p = []
    for block in query.split(128):
        weights = (-torch.cdist(block, train)).softmax(1)
        p.append(weights @ labels.float())
    return torch.cat(p).numpy()


def pair(y, old, new):
    a, b = (old >= .5) == y, (new >= .5) == y
    return dict(n=len(y), baseline_correct=int(a.sum()), correct=int(b.sum()),
                accuracy=float(b.mean()), fixed=int((~a & b).sum()), harmed=int((a & ~b).sum()))


def odds(p):
    return logit(np.clip(p, 1e-6, 1-1e-6))


def run(k):
    x, y, groups, ids = load_manifest()
    roster, labels, champ, known, later = load_four_member()
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(labels, y)
    _, _, peer, _, _ = load_representation()
    with np.load(ART / "causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        raw = z["causilo_full"]
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        old = z["parent"]
    path = ART / "dec02_three_action_repair_policy" / f"reserved-raw-80971_{k}_references.npz"
    with np.load(path) as z:
        t, q = z["train"], np.intersect1d(z["query"], np.flatnonzero(known))
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(y[t], z["y_train"])
    assert not np.intersect1d(groups[t], groups[q]).size
    assert k != 4 or np.array_equal(q, np.flatnonzero(later))
    dest = OUT / f"fold{k}.npz"
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(ids[q], z["query_ids"])
            np.testing.assert_array_equal(t, z["train"])
            native, unsupervised = z["native"], z["unsupervised"]
    else:
        print(f"fold={k} fit={len(t)} query={len(q)} seed={SEED} epochs={EPOCHS}", flush=True)
        train, query, numeric = features(x, t, q)
        yt = torch.tensor(y[t], dtype=torch.long)
        model = train_model(train, yt, numeric)
        native = neighbor_predict(train, query, yt, model)
        unsupervised = neighbor_predict(train, query, yt)
        with torch.inference_mode():
            direct = model(query[:8], None, train, yt, False)[:, 1].exp().numpy()
        np.testing.assert_allclose(native[:8], direct, rtol=3e-4, atol=1e-5)
        assert np.isfinite(native).all() and np.isfinite(unsupervised).all()
        np.savez_compressed(dest, query_ids=ids[q], train=t, query=q, train_ids=ids[t],
                            native=native, unsupervised=unsupervised, seed=SEED, epochs=EPOCHS,
                            author_revision=REV, peak_mib=check_memory())
    results = {}
    for name, p in (("59260190", champ[q]), ("59298023", peer[q])):
        for method, new in (("native", native), ("untrained", unsupervised),
                            ("learned_blend", expit(odds(p) + .25*(odds(native)-odds(raw[q])))),
                            ("untrained_blend", expit(odds(p) + .25*(odds(unsupervised)-odds(raw[q])))),
                            ("simple_old_2to1", expit(.75*odds(raw[q]) + .25*odds(native)
                                                       + np.where(old[q], 1, -1)*np.log(2)))):
            results[name+"_"+method] = pair(y[q], p, new)
    (OUT / f"fold{k}.json").write_text(json.dumps(results, indent=2)+"\n")
    print(json.dumps(results), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold", type=int, choices=range(5))
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    run(args.fold)
