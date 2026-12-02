"""Transfer the scored six-center Causilo support and routing to frozen native TabICLv2."""
import gzip
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import numpy as np
import pandas as pd
from scipy.special import expit, logit
import torch
from tabicl import TabICLClassifier
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import load_manifest
from scored_causilo_incumbent import load as load_parent
from scored_context_incumbent import load_cluster

ART = ROOT / "artifacts"
SUPPORT = ART / "causilo_cluster_context_d02"
BANK = ART / "dec02_three_action_repair_policy"
WEIGHT = ART / "pretrained/tabicl-classifier-v2-20260212.ckpt"
SAMPLER = ART / "causilo_d02/packages/causilo/v1_5/data/context_sampling.py"
OUT = ART / "tabicl_cluster_context_d02"
REPORT = ROOT / "reports/tabicl_cluster_context_d02"
PROTOCOL = Path(__file__).with_name("protocol.json")


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics(y, baseline, candidate, rows):
    before = (baseline[rows] >= .5) == y[rows]
    after = (candidate[rows] >= .5) == y[rows]
    fixed = int(np.sum(after & ~before))
    damaged = int(np.sum(before & ~after))
    return dict(rows=len(rows), fixed=fixed, damaged=damaged, net=fixed-damaged,
                correct_before=int(before.sum()), correct_after=int(after.sum()))


def estimate(x, y, ids, groups, support, ask, path, fingerprint, device):
    assert len(support) == 2048 and np.array_equal(support, np.unique(support))
    assert not np.intersect1d(groups[support], groups[ask]).size
    if path.exists():
        with np.load(path) as cache:
            np.testing.assert_array_equal(cache["support"], support)
            np.testing.assert_array_equal(cache["ask"], ask)
            np.testing.assert_array_equal(cache["support_ids"], ids[support])
            np.testing.assert_array_equal(cache["query_ids"], ids[ask])
            assert cache["fingerprint"].item() == fingerprint
            return cache["p"]
    start = time.monotonic()
    if len(ask):
        model = TabICLClassifier(n_estimators=1, model_path=WEIGHT, allow_auto_download=False,
                                 checkpoint_version=WEIGHT.name, device=device, batch_size=1,
                                 random_state=441, n_jobs=1, kv_cache=False, use_amp=False, use_fa3=False)
        model.fit(x.iloc[support], y[support])
        np.testing.assert_array_equal(model.classes_, [0,1])
        p = model.predict_proba(x.iloc[ask])[:, 1]
    else:
        p = np.array([], dtype=float)
    assert p.shape == (len(ask),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, support=support, support_ids=ids[support], support_labels=y[support],
                        ask=ask, query_ids=ids[ask], p=p, fingerprint=fingerprint)
    tmp.replace(path)
    print(f"{path.stem} {len(ask)} queries {time.monotonic()-start:.1f}s", flush=True)
    return p


def run():
    protocol = json.loads(PROTOCOL.read_text())
    assert sha(WEIGHT) == protocol["checkpoint_sha256"]
    assert importlib.metadata.version("tabicl") == "2.2.0"
    sampler = runpy.run_path(str(SAMPLER))["sample_context_rows"]
    x, y, groups, ids = load_manifest()
    scored_ids, labels, leader, known, later = load_cluster()
    prev_ids, _, parent, previous_known, _ = load_parent()
    np.testing.assert_array_equal(ids, prev_ids)
    np.testing.assert_array_equal(ids, scored_ids)
    np.testing.assert_array_equal(y, labels)
    np.testing.assert_array_equal(known, previous_known)
    n = len(y)
    leader, parent = leader[:n], parent[:n]
    with np.load(SUPPORT / "aligned.npz") as archive:
        np.testing.assert_array_equal(archive["ids"], ids[:n])
        np.testing.assert_array_equal(archive["evaluated"], known)
        np.testing.assert_allclose(leader, archive["half_delta"], atol=1e-12, rtol=0)
    assert x.shape == (12970, 15)
    # sklearn's categorical encoder expects numpy.nan for missing nominal entries.
    for name in x.select_dtypes(include=["string", "object"]).columns:
        x[name] = x[name].astype(object).where(x[name].notna(), np.nan)
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    source = x.copy()
    source.insert(0, "PassengerId", ids)
    encoded = source.to_csv(index=False).encode()
    csv_path = OUT / "model_inputs.csv.gz"
    if csv_path.exists():
        assert gzip.decompress(csv_path.read_bytes()) == encoded
    else:
        csv_path.write_bytes(gzip.compress(encoded, mtime=0))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    signature = {p.name: sha(p) for p in (Path(__file__), PROTOCOL, SAMPLER, csv_path)}
    signature.update(checkpoint=protocol["checkpoint_sha256"], device=device, torch=torch.__version__,
                     labels=hashlib.sha256(y.tobytes()).hexdigest())
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    scores = np.full((n, 2), np.nan)
    entries = {}
    for k in (4, 0, 1, 2, 3):
        with np.load(BANK / f"reserved-raw-80971_{k}_references.npz") as rows:
            np.testing.assert_array_equal(rows["ids"], ids)
            train = rows["train"]
            np.testing.assert_array_equal(y[train], rows["y_train"])
            ask = np.intersect1d(rows["query"], np.flatnonzero(known))
        assert not np.intersect1d(groups[train], groups[ask]).size
        ordinary = train[sampler(len(train), 2048, seed=441, member_index=0, labels=y[train])]
        scores[ask, 0] = estimate(x, y, ids, groups, ordinary, ask, OUT / f"fold{k}_ordinary.npz", fingerprint, device)
        assigned = []
        for center in range(6):
            with np.load(SUPPORT / f"fold{k}_cluster{center}.npz") as ref:
                selected = ref["selected"]
                subset = ref["ask"]
            assert np.isin(selected, train).all() and np.isin(subset, ask).all()
            scores[subset, 1] = estimate(x, y, ids, groups, selected, subset, OUT / f"fold{k}_cluster{center}.npz",
                                         fingerprint, device)
            assigned.extend(subset.tolist())
        np.testing.assert_array_equal(sorted(assigned), ask)
        assert np.isfinite(scores[ask]).all()
        # Cast native output to float64 before log odds for both arms.
        odds = logit(np.clip(scores, 1e-7, 1.-1.e-7))
        delta = .5 * (odds[:, 1] - odds[:, 0])
        combined = expit(logit(np.clip(leader, 1e-7, 1.-1.e-7)) + delta)
        replacement = expit(logit(np.clip(parent, 1e-7, 1.-1.e-7)) + delta)
        evaluated = np.isfinite(scores).all(1)
        modes = {"add_to_59258194": (leader, combined), "replace_causilo_delta": (leader, replacement),
                 "tabicl_retrieved_vs_ordinary": (scores[:, 0], scores[:, 1])}
        entries[k] = {name: metrics(y, a, b, ask) for name, (a,b) in modes.items()}
        print(f"fold {k} {entries[k]}", flush=True)
        status = "complete" if k == 3 else "running"
        if k == 0:
            early = entries[0]["add_to_59258194"]["net"]
            late = entries[4]["add_to_59258194"]["net"]
            if not (late >= 1 and early >= 0 and early + late >= 3):
                status = "stopped_after_pilot"
        result = dict(status=status, protocol=protocol, sources=signature, folds=entries, results={})
        for name, mask in (("all", evaluated), ("earlier", evaluated & ~later), ("later", evaluated & later)):
            test = np.flatnonzero(mask)
            result["results"][name] = {mode: metrics(y, a, b, test) for mode, (a,b) in modes.items()}
        np.savez_compressed(OUT / "aligned.npz", ids=ids[:n], y=y, known=known, later=later,
                            evaluated=evaluated, scores=scores, parent=parent, leader=leader,
                            primary=combined, replacement=replacement)
        (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        if status == "stopped_after_pilot":
            break


if __name__ == "__main__":
    with threadpool_limits(3):
        run()
