"""Read the real author rank tensor and change only five service ranks at model boundaries."""
from pathlib import Path
import gc
import json
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.lightpfn_d02.run import load_manifest
from experiments.new_foundation_models_d05 import run as prior
from experiments.receipt_index_directions_d05.run import FEES
from kaggle_workflow import sha256

REPORT = ROOT / "reports/inpriora_planet_rank_d06"
PROTOCOL = REPORT / "protocol.json"
ARMS = ("ordinary", "real", "sham")
PSEUDO = 64


def pseudo_planets(groups, planets, seed):
    rng = np.random.default_rng(seed)
    labels = np.unique(groups)
    home = []
    cells = {}
    for i, g in enumerate(labels):
        ix = np.flatnonzero(groups == g)
        known = planets[ix][planets[ix] != "?"]
        assert len(np.unique(known)) <= 1
        home.append(known[0] if len(known) else "?")
        cells.setdefault((len(ix), len(known)), []).append(i)
    reordered = np.array(home)
    for ix in cells.values():
        reordered[ix] = rng.permutation(reordered[ix])
    pseudo = np.where(planets == "?", "?", reordered[np.searchsorted(labels, groups)])
    np.testing.assert_array_equal(np.unique(planets, return_counts=True), np.unique(pseudo, return_counts=True))
    return pseudo


def fee_ranks(matrix, columns, original, reference, support_planet, query_planet, support_raw):
    new = original.copy()
    n = len(support_planet)
    refs = {}
    for k in columns:
        filled = np.where(np.isfinite(support_raw[:, k]), support_raw[:, k], reference.imputation[k])
        global_col = reference.sorted_columns[k]
        np.testing.assert_array_equal(np.sort(filled), global_col)
        nonpositive = np.searchsorted(global_col, 0, side="right") / n
        value = matrix[:, k]
        raw = np.where(np.isfinite(value), value, reference.imputation[k])
        author = (np.searchsorted(global_col, raw, "left") + np.searchsorted(global_col, raw, "right")) / (2*n)
        np.testing.assert_array_equal(original[0, :, k], author.astype(np.float32))
        for group in ("Earth", "Europa", "Mars"):
            ref = np.sort(filled[(support_planet == group) & (filled > 0)])
            which = (query_planet == group) & (value > 0)
            refs.setdefault(group, []).append(len(ref))
            if not len(ref) or not which.any():
                continue
            v = value[which]
            local = (np.searchsorted(ref, v, "left") + np.searchsorted(ref, v, "right")) / (2*len(ref))
            # Compare a tied empirical midrank directly against its definition.
            check = int(len(v)//2)
            assert local[check] == (np.sum(ref < v[check]) + .5*np.sum(ref == v[check])) / len(ref)
            local = nonpositive + (1-nonpositive)*local
            new[0, which, k] = (len(ref)*local + PSEUDO*author[which]) / (len(ref)+PSEUDO)
    valid = np.zeros(matrix.shape, bool)
    valid[:, columns] = (matrix[:, columns] > 0) & (query_planet[:, None] != "?")
    np.testing.assert_array_equal(new[0][~valid], original[0][~valid])
    assert np.isfinite(new).all() and ((0 <= new) & (new <= 1)).all()
    return new, {"changed_cells": int((new != original).sum()), "eligible_positive_cells": int(valid.sum()),
                 "max_abs_rank_change": float(abs(new-original).max()), "support_positive_by_planet": refs}


def evaluate_model(k, x, y, groups, ids, weight, probe):
    from inpriora import InprioraClassifier
    import torch
    start = time.monotonic()
    tag = f"fold{k}"
    t, q, s, src = prior.design(tag, ids, y)
    archive = prior.OUT / f"inpriora_{tag}.npz"
    with np.load(archive) as z:
        for key, expected in (("q", q), ("s", s), ("ids", ids[q]), ("labels", y[s]),
                              ("source", sha256(src)), ("protocol", sha256(prior.REPORT / "protocol.json"))):
            np.testing.assert_array_equal(z[key], expected)
        ordinary = z["p"]
    if probe:
        s = s[np.linspace(0, len(s)-1, 96, dtype=int)]
        q = q[np.linspace(0, len(q)-1, 32, dtype=int)]
    original = InprioraClassifier(n_estimators=1, model_path=str(weight.parent), device="cpu", offline=True,
                                  amp=False, cache="repr", n_jobs=1, random_seed=441)
    st = x.iloc[s].reset_index(drop=True)
    query = x.iloc[q].reset_index(drop=True)
    original.fit(st, y[s])
    assert original._wants_ranks() and original.device_.type == "cpu"
    assert original.n_estimators_actual_ == 1 and original.model_.column_stage.value_embedding.rank_linear is not None
    assert not set(groups[s]).intersection(groups[q])
    np.testing.assert_array_equal(original.classes_, [0, 1])
    ens = original.ensemble_
    method, = ens.ensemble_configs_
    order, classes = ens.ensemble_configs_[method][0]
    enc = original.X_encoder_
    encoded_names = [st.columns[i] for name, _, columns in enc.tfm_.transformers_ if name != "remainder" for i in columns]
    names = np.array(encoded_names)[ens.unique_filter_.features_to_keep_][order]
    columns = [int(np.flatnonzero(names == name).item()) for name in FEES]
    assert method == "none" and list(order) == list(range(len(names))) and classes == [0, 1]
    raw_train = ens.X_
    raw_query = ens.unique_filter_.transform(enc.transform(query))
    np.testing.assert_array_equal(raw_train[:, columns], st[FEES].to_numpy())
    np.testing.assert_array_equal(raw_query[:, columns], query[FEES].to_numpy())
    ctx, labels, native_s = ens.transform(X=None, mode="train")[method]
    val, native_q = ens.transform(enc.transform(query), mode="test")[method]
    np.testing.assert_array_equal(labels[0], y[s])
    home_s, home_q = (a.HomePlanet.astype("string").fillna("?").to_numpy(str) for a in (st, query))
    fake_s = pseudo_planets(groups[s], home_s, 76120+k)
    fake_q = pseudo_planets(groups[q], home_q, 77120+k)
    summary = {"train": len(t), "support": len(s), "query": len(q), "feature_order": names.tolist(),
               "pseudo_planet_changed_support": int((fake_s != home_s).sum()),
               "pseudo_planet_changed_query": int((fake_q != home_q).sum()), "arms": {}}
    spots = np.arange(len(q)) if probe else np.linspace(0, len(q)-1, 13, dtype=int)
    official = original.predict_proba(query.iloc[spots])[:, 1]
    if not probe:
        summary["ordinary_max_abs_archive_error"] = float(abs(official-ordinary[spots]).max())
        assert summary["ordinary_max_abs_archive_error"] < 2e-4
    # The following calls enter exactly the author methods used by public predict_proba.
    # Monitor the Torch tensors just before the build_cache/predict_query model calls.
    train_forward = original._model_store_cache
    query_forward = original._model_predict_query
    intended = {}
    def check_input(data, rank, train):
        raw_values, expected_rank = intended["train" if train else "query"]
        assert isinstance(rank, torch.Tensor) and rank.device.type == data.device.type == "cpu"
        np.testing.assert_array_equal(data.numpy(), raw_values.astype(np.float32))
        np.testing.assert_array_equal(rank.numpy(), expected_rank)
        assert data.shape == rank.shape and data.data_ptr() != rank.data_ptr()
    def checked_cache(data, target, *, mode, ranks):
        check_input(data, ranks, True)
        np.testing.assert_array_equal(target.numpy(), y[s][None])
        return train_forward(data, target, mode=mode, ranks=ranks)
    def checked_query(data, *, cache, ranks):
        check_input(data, ranks, False)
        return query_forward(data, cache=cache, ranks=ranks)
    original._model_store_cache = checked_cache
    original._model_predict_query = checked_query
    ordinary_cache = original.model_cache_.pop(method)
    del ordinary_cache
    predictions = {}
    if not probe:
        predictions["ordinary"] = ordinary
    for name in ARMS if probe else ARMS[1:]:
        if name == "ordinary":
            tr, te = native_s, native_q
            record = {}
        else:
            hs, hq = (home_s, home_q) if name == "real" else (fake_s, fake_q)
            tr, train_stats = fee_ranks(raw_train, columns, native_s, ens.rank_reference_, hs, hs, raw_train)
            te, query_stats = fee_ranks(raw_query, columns, native_q, ens.rank_reference_, hs, hq, raw_train)
            assert min(train_stats["changed_cells"], query_stats["changed_cells"]) > 0
            record = {"support": train_stats, "query": query_stats}
        intended["train"] = (ctx, tr)
        cache = original._build_group_cache(ctx, labels, tr, "repr")
        chunks = []
        for ix in np.array_split(np.arange(len(q)), (len(q)+127)//128):
            part = val[:, ix]
            rank = te[:, ix]
            intended["query"] = (part, rank)
            raw = original._cached_logits(part, cache, rank)[0]
            # Same class alignment, float64 averaging, temperature, and clipping as author single member.
            probs = original._softmax(raw[:, classes].astype(np.float64), original.temperature).clip(1e-12)
            probs /= probs.sum(axis=1, keepdims=True)
            chunks.append(probs[:, 1])
        predictions[name] = np.concatenate(chunks)
        assert predictions[name].shape == (len(q),) and np.isfinite(predictions[name]).all()
        summary["arms"][name] = record
        del cache
    if probe:
        delta = float(abs(predictions["ordinary"]-official).max())
        summary["ordinary_public_vs_noop_max_abs"] = delta
        assert delta < 1e-8
    for name in ARMS[1:]:
        delta = float(abs(predictions[name]-predictions["ordinary"]).max())
        assert delta > 1e-7
        summary["arms"][name]["max_abs_prediction_delta_from_author"] = delta
    original._model_store_cache = train_forward
    original._model_predict_query = query_forward
    summary["rss_peak_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2)
    summary["seconds"] = time.monotonic() - start
    tag = "probe" if probe else tag
    packet = REPORT / f"{tag}.npz"
    with packet.with_suffix(".tmp.npz").open("wb") as stream:
        np.savez_compressed(stream, s=s, q=q, support_labels=y[s], ids=ids[q], arms=ARMS,
                            p=np.stack([predictions[a] for a in ARMS]), protocol=sha256(PROTOCOL),
                            archive=sha256(archive))
    packet.with_suffix(".tmp.npz").replace(packet)
    summary["packet_sha256"] = sha256(packet)
    (REPORT / f"{tag}.json").write_text(json.dumps(summary, indent=2)+"\n")
    print(tag, summary["seconds"], summary["rss_peak_mib"], "MiB", flush=True)


def analyze(folds, ids, y):
    from experiments.booking_graph_variation_d05.export_tied_mean import load_members
    from experiments.causilo_full_control_d03.run import comparison
    from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
    refids, truth, members, known, _ = load_members()
    np.testing.assert_array_equal(refids, ids)
    np.testing.assert_array_equal(truth, y)
    anchor = members.mean(axis=0)
    qs, ps, by_fold = [], [], {}
    def metrics(q, p):
        base, real, sham = p
        return {name: {"native": comparison(y[q], base, v),
                       "transfer": comparison(y[q], anchor[q], replay(anchor[q], base, v, .25, 1e-7))}
                for name, v in zip(ARMS[1:], (real, sham), strict=True)}
    for k in folds:
        tag = f"fold{k}"
        path = REPORT / f"{tag}.npz"
        meta = json.loads((REPORT / f"{tag}.json").read_text())
        assert sha256(path) == meta["packet_sha256"]
        _, q, s, _ = prior.design(tag, ids, y)
        with np.load(path) as z:
            for key, value in [("s", s), ("q", q), ("ids", ids[q]), ("support_labels", y[s]),
                               ("arms", ARMS), ("protocol", sha256(PROTOCOL))]:
                np.testing.assert_array_equal(z[key], value)
            ps.append(z["p"])
        qs.append(q)
        by_fold[tag] = metrics(q, ps[-1])
    q = np.concatenate(qs)
    assert len(np.unique(q)) == len(q) and known[q].all()
    if len(folds) == 5:
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(known))
    pooled = metrics(q, np.concatenate(ps, axis=1))
    real, sham = pooled["real"], pooled["sham"]
    n = real["native"]
    passed = (real["transfer"]["net"] > max(sham["transfer"]["net"], 0)
              and by_fold["fold4"]["real"]["transfer"]["net"] >= 0
              and (n["net"] > 0 or n["after_log_loss"] < n["before_log_loss"]))
    return {"by_fold": by_fold, "pooled": pooled, "passes": bool(passed)}


def main():
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    code = ROOT / "artifacts/inpriora_d05/source"
    sys.path.insert(0, str(code/"src"))
    weight = ROOT / "artifacts/inpriora_d05/release/classifier/model.safetensors"
    assert sha256(weight) == json.loads((prior.REPORT/"protocol.json").read_text())["inpriora"]["sha256"]
    x, y, groups, ids = load_manifest()
    for col in prior.CATEGORIES:
        x[col] = pd.Categorical(x[col])
    def run(k, probe=False):
        tag = "probe" if probe else f"fold{k}"
        path = REPORT / f"{tag}.json"
        if path.is_file():
            with np.load(REPORT / f"{tag}.npz") as z:
                assert z["protocol"].item() == sha256(PROTOCOL)
            assert json.loads(path.read_text())["packet_sha256"] == sha256(REPORT / f"{tag}.npz")
        else:
            evaluate_model(k, x, y, groups, ids, weight, probe)
            gc.collect()
    run(4, probe=True)
    for k in (4, 0):
        run(k)
    result = {"screen": analyze((4, 0), ids, y), "protocol": sha256(PROTOCOL)}
    if result["screen"]["passes"]:
        for k in (1, 2, 3):
            run(k)
        result["full"] = analyze(range(5), ids, y)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2)+"\n")
    print("screen", result["screen"]["passes"], result["screen"]["pooled"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
