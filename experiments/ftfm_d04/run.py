"""Test FTFM's eight native views against TabICLv2 on exactly the same labelled support."""
import argparse
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

for key in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.ftfm_d04.fetch import OUT, REPORT, SOURCE, WEIGHTS, WEIGHT_SHA, digest
from experiments.tababax_probe_d03.run import read_rows, paired
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import load_eight_region, load_crossed_region


def fit(fold, smoke):
    x, y, ids, support, query = read_rows(fold)
    if smoke:
        rng = np.random.default_rng(441)
        support = np.sort(rng.choice(support, 64, replace=False))
        query = np.sort(rng.choice(query, 24, replace=False))
    tag = ("smoke" if smoke else "full" if fold == "full" else f"fold{fold}")
    path = OUT / f"{tag}.npz"
    if path.exists():
        with np.load(path) as z:
            for key, value in (("support", support), ("query", query), ("query_ids", ids[query]),
                               ("support_ids", ids[support]), ("support_labels", y[support])):
                np.testing.assert_array_equal(z[key], value)
        return
    sys.path.insert(0, str(SOURCE))
    from ftfm import FTFMClassifier

    assert digest(WEIGHTS / "model.safetensors") == WEIGHT_SHA
    start = time.monotonic()
    with tempfile.TemporaryDirectory(dir=OUT) as scratch:
        os.environ["FTFM_CONTEXT_DIR"] = scratch
        model = FTFMClassifier(model_path=WEIGHTS, allow_auto_download=False, n_estimators=8,
                               random_state=441, device="cpu", fit_batch_size=128, predict_batch_size=128,
                               view_batch_size=1, offload_contexts=True)
        model.fit(x.iloc[support], y[support])
        assert len(model.views_) == 8
        np.testing.assert_array_equal(model.classes_, [0, 1])
        probability = model.predict_proba(x.iloc[query])
        assert probability.shape == (len(query), 2) and np.isfinite(probability).all()
        assert ((probability >= 0) & (probability <= 1)).all() and np.ptp(probability[:, 1]) > .01
        np.testing.assert_allclose(probability.sum(1), 1, atol=1e-5)
        if smoke:
            repeated = model.predict_proba(x.iloc[query[::-1]])[::-1]
            np.testing.assert_allclose(repeated, probability, atol=5e-6, rtol=0)
        seconds = time.monotonic() - start
    np.savez_compressed(path, p=probability[:, 1].astype(float), support=support, query=query,
                        query_ids=ids[query], support_ids=ids[support], support_labels=y[support],
                        checkpoint_sha256=WEIGHT_SHA, seconds=seconds, views=8,
                        peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    print(tag, round(seconds,1), round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20), flush=True)


def scores(t):
    y = t[:, 0].astype(bool)
    old, new = t[:, 1] >= .5, t[:, 2] >= .5
    directions = {}
    for direction, mask in (("false_to_true", ~old & new), ("true_to_false", old & ~new)):
        corrected = int((new[mask] == y[mask]).sum())
        harmed = int(mask.sum()) - corrected
        directions[direction] = dict(changed=int(mask.sum()), corrected=corrected, harmed=harmed,
                                     net=corrected-harmed)
    return dict(native=paired(t[:, 0], t[:, 1], t[:, 2]), native_directions=directions,
                transferred=paired(t[:, 0], t[:, 3], t[:, 4]),
                transferred_on_59326492=paired(t[:, 0], t[:, 5], t[:, 6]))


def evaluate(folds):
    ids, y, parent, known, later = load_eight_region()
    second_ids, second_y, crossed, second_known, _ = load_crossed_region()
    for a, b in ((ids, second_ids), (y, second_y), (known, second_known)):
        np.testing.assert_array_equal(a, b)
    report = dict(reference=59325896, setup="FTFM-1 and TabICLv2, eight views, frozen ordinary 2048-row supports, same query IDs and seed 441; update one half of the odds difference on the scored eight-region parent. Test folds 4,0 first; expand only if native and adjusted correct counts both improve in aggregate.", folds={})
    columns = []
    for k in folds:
        ordinary = ROOT / f"artifacts/tabicl_cluster_context_d02/fold{k}_ordinary.npz"
        with np.load(OUT/f"fold{k}.npz") as z, np.load(ordinary) as ctx, np.load(
                ROOT/f"artifacts/tabicl_eight_view_d03/fold{k}_ordinary.npz") as ctl:
            q = z["query"]
            assert known[q].all() and (later[q] == (k == 4)).all()
            np.testing.assert_array_equal(z["query_ids"], ids[q])
            np.testing.assert_array_equal(z["support_ids"], ctx["support_ids"])
            np.testing.assert_array_equal(z["support"], ctx["support"])
            np.testing.assert_array_equal(z["support_labels"], y[z["support"]])
            np.testing.assert_array_equal(ctl["query"], q)
            assert str(ctl["source_hash"]) == digest(ordinary) and int(ctl["members"]) == 8
            ftfm, tabicl = z["p"], ctl["p"]
            updated = replay(parent[q], tabicl, ftfm, .5, .001)
            crossed_update = replay(crossed[q], tabicl, ftfm, .5, .001)
            row = np.column_stack((y[q], tabicl, ftfm, parent[q], updated, crossed[q], crossed_update))
            report["folds"][str(k)] = dict(**scores(row),seconds=float(z["seconds"]),peak_mib=float(z["peak_mib"]))
            columns.append(row)
    report["pooled"] = scores(np.concatenate(columns))
    report["eligible"] = min(report["pooled"][key]["net"] for key in ("native", "transferred")) > 0
    (REPORT/("five.json" if len(folds)==5 else "pilot.json")).write_text(json.dumps(report, indent=2)+"\n")
    print(report["eligible"], {k:v["net"] for k,v in report["pooled"].items() if "net" in v}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["smoke","fit","pilot","five"])
    parser.add_argument("--fold", choices=["0","1","2","3","4","full"], default="4")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        if args.command in ("smoke","fit"):
            fit("full" if args.fold == "full" else int(args.fold), args.command == "smoke")
        else:
            evaluate([4,0] if args.command == "pilot" else [4,0,1,2,3])
