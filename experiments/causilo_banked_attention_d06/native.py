"""Preserve full query attention while fitting support K/V projections in disjoint banks."""

import gc
import json
import resource
from pathlib import Path
import sys
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RELEASE = ROOT / "artifacts/causilo_d02"
sys.path.insert(0, str(RELEASE / "packages"))
import numpy as np
import torch
from causilo import CausiloClassifier
from causilo.v1_5.nn.cache import BlockCache, KVPair
from causilo.v1_5.nn.prediction import PredictionBlock
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/causilo_banked_attention_d06"
REPORT = ROOT / "reports" / OUT.name
FEE = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall"]
WEIGHT = "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"


def rows(tag, ids, y):
    name = "fold4" if tag == "probe" else tag
    t, q = get_rows(name)
    if name.startswith("alt"):
        src = ROOT / "artifacts/independent_booking_partition_d05" / f"fold{name[3:]}.npz"
        with np.load(src) as z:
            s = z["anchor"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["anchor_labels"], y[s])
    else:
        src = ROOT / "artifacts/tabicl_cluster_context_d02" / f"{name}_ordinary.npz"
        with np.load(src) as z:
            s = z["support"]
            np.testing.assert_array_equal(z["ask"], q)
            np.testing.assert_array_equal(z["support_ids"], ids[s])
            np.testing.assert_array_equal(z["support_labels"], y[s])
    assert len(np.unique(s)) == 2048 and np.isin(s, t).all()
    if tag == "probe":
        s = s[np.linspace(0, len(s)-1, 128, dtype=int)]
        q = q[np.linspace(0, len(q)-1, 33, dtype=int)]
    assert not np.isin(ids[s].astype("U4"), ids[q].astype("U4")).any()
    return s, q, sha256(src)


def make_cache(block, encoded, bank):
    cache = BlockCache()
    for flag in np.unique(bank):
        index = torch.from_numpy(np.flatnonzero(bank == flag))
        sub = block.build_context(encoded.index_select(-2, index), weights=None)
        for layer, pair in sub.layers.items():
            if layer not in cache.layers:
                shape = (*pair.key.shape[:-2], len(bank), pair.key.shape[-1])
                cache.layers[layer] = KVPair(pair.key.new_empty(shape), pair.value.new_empty(shape))
            cache.layers[layer].key.index_copy_(-2, index, pair.key)
            cache.layers[layer].value.index_copy_(-2, index, pair.value)
        del sub
    return cache


def score(model, x, q):
    return np.concatenate([model.predict_proba(x.iloc[q[i:i+64]])[:, 1] for i in range(0, len(q), 64)])


def layer_error(a, b, layer):
    t, u = a.layers[layer], b.layers[layer]
    return max((t.key-u.key).abs().max().item(), (t.value-u.value).abs().max().item())


def run(tag, x, ids, y):
    s, q, source = rows(tag, ids, y)
    path = OUT / f"{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            for key, v in (("s", s), ("q", q), ("labels", y[s]), ("ids", ids[q]), ("protocol", sha256(REPORT/"protocol.json")), ("source",source)):
                np.testing.assert_array_equal(z[key], v)
        return
    real = (x[FEE].iloc[s].to_numpy(float) > 0).any(1)
    shuffled = real.copy()
    rng = np.random.default_rng(6721)
    for label in (0,1):
        hit = y[s] == label
        shuffled[hit] = rng.permutation(real[hit])
        assert shuffled[hit].sum() == real[hit].sum()
    before = PredictionBlock.build_context
    captured = []

    def capture(block, enriched, *, weights=None):
        assert weights is None
        captured.append(enriched.detach().clone())
        return before(block, enriched, weights=weights)

    model = CausiloClassifier(checkpoint_path=RELEASE/"model.safetensors", device="cpu", n_estimators=1,
                              random_state=441, max_context=2048, use_kv_cache=True)
    with patch.object(PredictionBlock, "build_context", capture):
        model.fit(x.iloc[s], y[s])
    state = model._engine.state
    np.testing.assert_array_equal(state.dataset.targets, y[s])
    assert len(captured) == len(state.caches) == 1
    encoded = captured.pop()
    assert encoded.shape[:2] == (1, len(s))
    native_cache = state.caches[0]
    dense = native_cache.prediction
    block = model._engine.model.prediction
    p = [score(model, x, q)]
    spot = np.linspace(len(q)-1, 0, min(32, len(q)), dtype=int)
    audit = {}
    for name, bank in (("intact", np.zeros(len(s), bool)), ("actual", real), ("sham", shuffled)):
        native_cache.prediction = make_cache(block, encoded, bank)
        errors = [layer_error(dense, native_cache.prediction, i) for i in range(len(dense.layers))]
        assert errors[0] < 8e-5, errors
        if name == "intact":
            assert max(errors) < 8e-5, errors
            expected = p[0]
        else:
            assert max(errors[1:]) > 1e-4, errors
            expected = score(model, x, q)
            p.append(expected)
        error = np.max(abs(expected[spot]-score(model, x, q[spot]))).item()
        assert error < 5e-5, error
        audit[name] = {"errors_by_layer": errors, "reordered_error": error}
        native_cache.prediction = dense
    protocol = sha256(REPORT/"protocol.json")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, s=s, q=q, ids=ids[q], labels=y[s], support=ids[s], real=real, sham=shuffled,
                        p=p, protocol=protocol, source=source, audit=json.dumps(audit))
    tmp.replace(path)
    result = {"sha256":sha256(path), "support_rows":len(s), "query_rows":len(q), "paid_rows":int(real.sum()),
              "changed_bank":int(np.sum(real != shuffled)), "audit":audit,
              "peak_rss_bytes":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
              "mean_abs_probability_change":np.abs(p[1]-p[0]).mean().item(),
              "max_abs_probability_change":np.abs(p[1]-p[0]).max().item(),
              "native_decisions_changed":int(((p[1] >= .5) != (p[0] >= .5)).sum())}
    (REPORT/f"{tag}.json").write_text(json.dumps(result, indent=2)+"\n")
    print(tag, {k:v for k,v in result.items() if k != "audit"}, flush=True)
    del model, state, captured, encoded, dense, block
    gc.collect()


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    assert sha256(RELEASE/"model.safetensors") == WEIGHT
    features, labels, _, roster = load_manifest()
    with torch.inference_mode():
        for tag in sys.argv[1:]:
            run(tag, features, roster, labels)
