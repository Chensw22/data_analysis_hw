"""Freeze full-roster TabICLv2 retrieval and its agreed increment with scored Causilo."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import runpy
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_cluster_context_d02.consensus import CLIP, WEIGHT as FRACTION, replay
from experiments.tabicl_cluster_context_d02.run import (OUT, WEIGHT, SAMPLER, PROTOCOL, estimate,
                                                        load_manifest, sha, torch, threadpool_limits)
from kaggle_workflow import validate_submission
from scored_context_incumbent import load_cluster

VERSION = "rank_first_cluster_consensus"
DEST = ROOT / "artifacts" / f"proposal_{VERSION}"
REPORT = ROOT / "reports" / f"proposal_{VERSION}"
PACKET = DEST / "prediction_packet.npz"
CLUSTER = ROOT / "artifacts/proposal_rank_first_cluster_context/prediction_packet.npz"
LOCAL = ROOT / "reports/tabicl_cluster_context_d02/consensus.json"


def forecast():
    data, y, groups, ids = load_manifest()
    primary_ids, labels, primary, _, _ = load_cluster()
    np.testing.assert_array_equal(ids, primary_ids)
    np.testing.assert_array_equal(y, labels)
    assert data.shape == (12970,15) and len(y) == 8693
    assert not np.intersect1d(groups[:len(y)], groups[len(y):]).size
    for col in data.select_dtypes(include=["string", "object"]).columns:
        data[col] = data[col].astype(object).where(data[col].notna(), np.nan)
    source = data.copy()
    source.insert(0, "PassengerId", ids)
    csv_path = OUT / "model_inputs.csv.gz"
    assert gzip.decompress(csv_path.read_bytes()) == source.to_csv(index=False).encode()
    del source
    assert sha(WEIGHT) == json.loads(PROTOCOL.read_text())["checkpoint_sha256"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    torch.set_num_threads(3)
    signature = {"weights": sha(WEIGHT), "inputs": sha(csv_path), "official_cluster_packet": sha(CLUSTER),
                 "sampler": sha(SAMPLER), "prediction_code": sha(Path(estimate.__code__.co_filename)),
                 "freeze_code": sha(Path(__file__)), "protocol": sha(PROTOCOL), "torch": torch.__version__,
                 "device": device, "train_labels": hashlib.sha256(y.tobytes()).hexdigest()}
    fingerprint = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()
    q = np.arange(len(y),len(ids))
    train = np.arange(len(y))
    sample = runpy.run_path(str(SAMPLER))["sample_context_rows"]
    ordinary = train[sample(len(train), 2048, seed=441, member_index=0, labels=y)]
    t_native = estimate(data, y, ids, groups, ordinary, q, OUT/"full_ordinary.npz", fingerprint, device)
    t_local = np.full(len(q), np.nan)
    with np.load(CLUSTER) as scored:
        np.testing.assert_array_equal(scored["ids"], ids[q])
        np.testing.assert_array_equal(scored["full_train_ids"], ids[train])
        c_native, c_local = scored["original"], scored["conditional"]
        supports, routing = scored["context_train_indices"], scored["query_cluster"]
    assert supports.shape == (6,2048) and routing.shape == (4277,) and np.array_equal(np.unique(routing),np.arange(6))
    for center, support in enumerate(supports):
        where = routing == center
        t_local[where] = estimate(data, y, ids, groups, support, q[where], OUT/f"full_cluster{center}.npz", fingerprint, device)
    assert np.isfinite(t_local).all()
    tmp = PACKET.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids[q], train_ids=ids[train], parent=primary[q], causilo_native=c_native,
                        causilo_local=c_local, tabicl_native=t_native, tabicl_local=t_local, ordinary_support=ordinary,
                        cluster_supports=supports, routing=routing, weight=FRACTION, clip=CLIP, device=device,
                        signature=json.dumps(signature, sort_keys=True))
    tmp.replace(PACKET)


def verify():
    roster, y, full_parent, _, _ = load_cluster()
    with np.load(PACKET) as z, np.load(CLUSTER) as c:
        ids, parent, cn, cl, tn, tl = (z[key] for key in ("ids", "parent", "causilo_native", "causilo_local",
                                                          "tabicl_native", "tabicl_local"))
        np.testing.assert_array_equal(roster[len(y):], ids)
        np.testing.assert_array_equal(roster[:len(y)], z["train_ids"])
        np.testing.assert_array_equal(full_parent[len(y):], parent)
        np.testing.assert_array_equal(c["ids"], ids)
        np.testing.assert_array_equal(c["original"], cn)
        np.testing.assert_array_equal(c["conditional"], cl)
        np.testing.assert_array_equal(c["context_train_indices"], z["cluster_supports"])
        np.testing.assert_array_equal(c["query_cluster"], z["routing"])
        assert z["weight"].item() == FRACTION and z["clip"].item() == CLIP
        device = z["device"].item()
        with np.load(OUT/"full_ordinary.npz") as ordinary:
            np.testing.assert_array_equal(ordinary["support"], z["ordinary_support"])
            np.testing.assert_array_equal(ordinary["query_ids"], ids)
            np.testing.assert_array_equal(ordinary["p"], tn)
        for center in range(6):
            with np.load(OUT/f"full_cluster{center}.npz") as rows:
                where = z["routing"] == center
                np.testing.assert_array_equal(rows["support"], z["cluster_supports"][center])
                np.testing.assert_array_equal(rows["query_ids"], ids[where])
                np.testing.assert_array_equal(rows["p"], tl[where])
    result, agreement, shared = replay(parent, cn, cl, tn, tl)
    assert np.isfinite(result).all() and ((result>=0)&(result<=1)).all()
    np.testing.assert_array_equal(result[~agreement], parent[~agreement])
    flags = (result >= .5) != (parent >= .5)
    assert not np.any(flags & ~agreement)
    csv = DEST/"submission.csv"
    df = pd.DataFrame({"PassengerId": ids, "Transported": result >= .5})
    if not csv.exists():
        df.to_csv(csv, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(csv), df, check_dtype=False)
    probs = DEST/"test_probabilities.csv"
    if not probs.exists():
        pd.DataFrame({"PassengerId": ids, "probability": result, "reload_probability": result}).to_csv(probs, index=False)
    restored = pd.read_csv(probs, float_precision="round_trip")
    np.testing.assert_array_equal(restored.PassengerId, ids)
    np.testing.assert_array_equal(restored.probability, result)
    np.testing.assert_array_equal(restored.reload_probability, result)
    checked = validate_submission(csv, ROOT/"data/official/test.csv")
    local = json.loads(LOCAL.read_text())
    assert checked["valid"] and local["eligible_for_full_fit"] and local["reference"] == "59258194"
    sources = (Path(__file__), PROTOCOL, Path(estimate.__code__.co_filename), Path(replay.__code__.co_filename),
               ROOT/"experiments/lightpfn_d02/run.py", ROOT/"scored_context_incumbent.py", ROOT/"data/official/train.csv",
               ROOT/"data/official/test.csv", LOCAL, WEIGHT, CLUSTER, SAMPLER, OUT/"model_inputs.csv.gz")
    manifest = {**checked, "version": VERSION, "parent_submission_ref": "59258194", "training_rows": len(y),
                "changed": int(flags.sum()), "model_sha256": sha(PACKET), "reload_difference": 0,
                "source_sha256": {str(path.relative_to(ROOT)): sha(path) for path in sources}}
    selection = {"version": VERSION, "weight": FRACTION, "clip": CLIP, "model_seed": 441, "support": 2048,
                 "members_per_arm": 1, "centers": 6, "device": device, "agreement": int(agreement.sum()),
                 "nonzero_shared": int(np.count_nonzero(shared)), "false_to_true": int(np.sum(flags & (result >= .5))),
                 "true_to_false": int(np.sum(flags & (result < .5))), "offline": local["results"], "method": local["rule"]}
    for folder in (DEST, REPORT):
        for filename, value in (("manifest.json", manifest), ("selection.json", selection)):
            path = folder/filename
            if path.exists():
                assert json.loads(path.read_text()) == value, path
            else:
                path.write_text(json.dumps(value, indent=2)+"\n")
    print(json.dumps({k: manifest[k] for k in ("changed", "sha256", "model_sha256")} |
                     {k: selection[k] for k in ("agreement", "true_to_false", "false_to_true")}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    assert json.loads(LOCAL.read_text())["eligible_for_full_fit"]
    DEST.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(3):
        if not args.verify_only and not PACKET.exists():
            forecast()
        verify()
