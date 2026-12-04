"""Build Hellinger signatures from the last sample-attention layer, or fit one routed expert."""
import os
from pathlib import Path
import sys
from unittest.mock import patch

for option in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS",
               "NUMEXPR_NUM_THREADS"):
    os.environ[option] = "1"

import numpy as np
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tabicl._model import attention
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_attention_bias_d04.panel import WEIGHT_SHA
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_row_representation_d03 import run as native
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/tabicl_attention_retrieval_d04"
PREVIOUS = ROOT / "artifacts/tabicl_attention_bias_d04"


def raw_bins(frame):
    categoricals = ["HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP"]
    spending = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall", "TotalPaid"]
    numeric = frame.drop(columns=categoricals).copy()
    numeric[spending] = np.log1p(numeric[spending])
    missing = numeric.isna().to_numpy(float)
    filled = SimpleImputer(strategy="median").fit_transform(numeric)
    continuous = StandardScaler().fit_transform(filled)
    cats = frame[categoricals].astype("string").fillna("?")
    indicators = OneHotEncoder(sparse_output=False).fit_transform(cats)
    data = np.column_stack((continuous, missing, indicators))
    return KMeans(n_clusters=32, n_init=10, random_state=441, algorithm="lloyd").fit_predict(data)


def accumulate(query, key, same_order, bins):
    """Return average head mass per bin after excluding all same-booking keys within each head."""
    group_mass = []
    for start in range(0, len(same_order), 48):
        end = min(start + 48, len(same_order))
        scores = query[:,start:end] @ key.transpose(-1,-2) / np.sqrt(key.shape[-1])
        forbidden = same_order[start:end]
        scores.masked_fill_(forbidden[None], float("-inf"))
        weights = scores.softmax(-1)
        assert not torch.any(weights.masked_select(forbidden[None]))
        group_mass.append((weights.mean(0) @ bins).detach().numpy())
    out = np.concatenate(group_mass)
    np.testing.assert_allclose(out.sum(axis=-1), 1., atol=8e-7)
    return out


def cached_signatures(model, frame, rows, groups, anchor, bins):
    native_sdpa = attention.sdpa_with_flattened_batch
    active = False
    def enter(module, args, kwargs):
        nonlocal active
        assert not active and kwargs.get("cached_kv") is not None and kwargs.get("train_size") is None
        active = True

    def leave(module, args, output):
        nonlocal active
        assert active
        active = False

    def observe(q, k, v, attn_mask=None, dropout_p=0., ssmax_layer=None):
        output = native_sdpa(q, k, v, attn_mask, dropout_p, ssmax_layer)
        if active:
            assert attn_mask is None and dropout_p == 0.
            assert q.shape[:3] == (1, 8, len(held)) and k.shape[:3] == (1, 8, len(anchor))
            scaled = q if ssmax_layer is None else ssmax_layer(q, len(anchor))
            views.append(accumulate(scaled[0], k[0], forbidden, bins))
        return output

    last = model.model_.icl_predictor.tf_icl.blocks[-1]
    before = last.register_forward_pre_hook(enter, with_kwargs=True)
    after = last.register_forward_hook(leave)
    signatures, predictions = [], []
    try:
        with patch.object(attention, "sdpa_with_flattened_batch", observe):
            for start in range(0, len(rows), 448):
                held = rows[start:start+448]
                forbidden = torch.from_numpy(groups[held, None] == groups[anchor][None, :])
                views = []
                predictions.append(model.predict_proba(frame.iloc[held])[:,1])
                assert len(views) == 4 and not active
                signatures.append(np.sqrt(np.mean(views, axis=0, dtype=float)))
    finally:
        before.remove()
        after.remove()
    return np.vstack(signatures), np.concatenate(predictions)


def from_projections(path, anchor, held, groups, bins):
    with np.load(path) as z:
        np.testing.assert_array_equal(z["query"], held)
        np.testing.assert_array_equal(z["support"], anchor)
        assert str(z["model_sha256"]) == WEIGHT_SHA
        q, k, p = z["query_projection"], z["key_projection"], z["native_p"]
    forbidden = torch.from_numpy(groups[held,None] == groups[anchor][None,:])
    mass = [accumulate(torch.from_numpy(query), torch.from_numpy(key), forbidden, bins) for query,key in zip(q,k)]
    return np.sqrt(np.mean(mass, axis=0, dtype=float)), p


def geometry(tag):
    frame, y, ids, train, held, anchor, _, _, input_hash = inputs(tag)
    groups = np.char.partition(ids.astype(str), "_")[:,0]
    assert not np.intersect1d(groups[train], groups[held]).size
    assert sha256(native.four.WEIGHT) == WEIGHT_SHA
    assignment = raw_bins(frame.iloc[anchor])
    bin_sizes = np.bincount(assignment, minlength=32)
    assert bin_sizes.min() > 0
    bins = torch.from_numpy(np.eye(32, dtype=np.float32)[assignment])
    model = native.estimator(4, "kv")
    model.fit(frame.iloc[anchor], y[anchor])
    np.testing.assert_array_equal(model.ensemble_generator_.y_, y[anchor])
    saved = PREVIOUS / f"{tag}_ordinary.npz"
    expected_replay = 0.
    projection_error = 0.
    if saved.exists():
        held_sign, held_p = from_projections(saved, anchor, held, groups, bins)
        idx = np.unique(np.linspace(0, len(held)-1, 37, dtype=int))
        all_sig, all_p = cached_signatures(model, frame, np.r_[held[idx], train], groups, anchor, bins)
        probe, train_sign = np.split(all_sig, [len(idx)])
        projection_error = float(np.max(np.abs(probe - held_sign[idx])))
        expected_replay = float(np.max(np.abs(all_p[:len(idx)] - held_p[idx])))
        assert projection_error < 2e-5 and expected_replay < 1e-4, (projection_error, expected_replay)
    else:
        both_sign, both_p = cached_signatures(model, frame, np.r_[train, held], groups, anchor, bins)
        train_sign, held_sign = np.split(both_sign, [len(train)])
        held_p = both_p[len(train):]
    with np.load(native.four.OUT / f"{tag}_ordinary.npz") as ordinary:
        np.testing.assert_array_equal(held, ordinary["query"])
        expected_replay = max(expected_replay,float(np.abs(ordinary["p"]-held_p).max()))
        assert expected_replay < 1e-4
    for signature in (train_sign, held_sign):
        np.testing.assert_allclose(np.square(signature).sum(-1), 1., atol=8e-7)
        assert np.isfinite(signature).all() and np.all(signature >= 0.)
    model = KMeans(n_clusters=6,n_init=10,random_state=441,algorithm="lloyd").fit(train_sign)
    supports = np.stack([np.sort(train[np.argsort(distance,kind="stable")[:2048]])
                         for distance in model.transform(train_sign).T])
    route = model.predict(held_sign)
    mask_rows = np.isin(groups[train], groups[anchor])
    dest = OUT / f"{tag}_geometry.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, train=train, query=held, anchor=anchor, ids=ids[held], anchor_ids=ids[anchor],
                        anchor_bins=assignment, bin_sizes=bin_sizes, train_signature=train_sign,
                        query_signature=held_sign, center=model.cluster_centers_, support=supports,
                        route=route, cluster_sizes=np.bincount(model.labels_, minlength=6),
                        same_order_masked_train_rows=mask_rows.sum(), ordinary_replay_error=expected_replay,
                        signature_replay_error=projection_error, reused_projections=saved.exists(),
                        inputs_sha256=input_hash, classifier_sha256=WEIGHT_SHA)
    tmp.replace(dest)
    print(tag, "geometry", np.bincount(route,minlength=6), "signature error", projection_error, flush=True)


def expert(tag, c):
    frame, y, ids, train, held, anchor, _, _, input_hash = inputs(tag)
    with np.load(OUT / f"{tag}_geometry.npz") as g:
        assert str(g["inputs_sha256"]) == input_hash
        support, ask = g["support"][c], held[g["route"] == c]
    assert len(np.unique(support)) == 2048 and np.isin(support,train).all()
    p = np.empty(0)
    if len(ask):
        model = native.estimator(4, False)
        model.fit(frame.iloc[support], y[support])
        p = model.predict_proba(frame.iloc[ask])[:,1].astype(float)
    assert np.isfinite(p).all()
    dest = OUT / f"{tag}_cluster{c}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, support=support, query=ask, ids=ids[ask], support_ids=ids[support], p=p,
                        seed=441, members=4, geometry_sha256=sha256(OUT/f"{tag}_geometry.npz"))
    tmp.replace(dest)
    print(tag, "expert", c, len(p), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if sys.argv[2] == "geometry":
            geometry(sys.argv[1])
        else:
            expert(sys.argv[1], int(sys.argv[2]))
