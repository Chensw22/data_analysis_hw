"""Measure TabAbax and TabICL retrieval effects using the identical six regional support sets."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tababax_probe_d03 import run as probe

import numpy as np
from scipy.special import expit, logit
from tababax import TabAbaxClassifier
from threadpoolctl import threadpool_limits
import torch
from scored_context_incumbent import load_four_member, load_representation
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay

ART = ROOT / "artifacts"
FOLDER = ART / "tababax_representation_d03"
DOC = ROOT / "reports/tababax_representation_d03"
GEO = ART / "tabicl_row_representation_d03"
WEIGHT = probe.ART / "classifier.ckpt"
CLIP = 1e-7
WEIGHT_DELTA = .5


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(k):
    tag = "full" if k == "full" else f"fold{k}"
    x, y, ids, ordinary, query = probe.read_rows(k)
    groups = np.array([i[:4] for i in ids])
    with np.load(GEO / f"{tag}_geometry.npz") as g:
        np.testing.assert_array_equal(g["anchor"], ordinary)
        np.testing.assert_array_equal(g["query"], query)
        train, supports, assignment = g["train"], g["support"], g["assign"]
    if k == "full":
        expected = np.arange(len(y))
    else:
        with np.load(ART / "dec02_three_action_repair_policy/design.npz") as d:
            expected = np.flatnonzero((d["folds"][0, :len(y)] != k) & ~d["reserved"][:len(y)])
    np.testing.assert_array_equal(train, expected)
    assert supports.shape == (6, 2048) and np.isin(supports, train).all()
    assert np.isin(assignment, np.arange(6)).all() and len(assignment) == len(query)
    assert not np.intersect1d(groups[train], groups[query]).size
    arms = [("ordinary", ordinary, query)]
    for c, support in enumerate(supports):
        assert len(np.unique(support)) == len(support)
        q = query[assignment == c]
        with np.load(GEO / f"{tag}_cluster{c}.npz") as control:
            np.testing.assert_array_equal(support, control["support"])
            np.testing.assert_array_equal(q, control["query"])
        arms.append((f"cluster{c}", support, q))
    return tag, x, y, ids, query, arms


def fit(k):
    tag, x, y, ids, _, arms = inputs(k)
    chk = json.loads((probe.REPORT / "release.json").read_text())["classification"]["sha256"]
    assert digest(WEIGHT) == chk
    for arm, support, query in arms:
        file = FOLDER / f"{tag}_{arm}.npz"
        if file.is_file():
            with np.load(file) as z:
                np.testing.assert_array_equal(z["support"], support)
                np.testing.assert_array_equal(z["query"], query)
                np.testing.assert_array_equal(z["support_ids"], ids[support])
                np.testing.assert_array_equal(z["query_ids"], ids[query])
                assert str(z["checkpoint"]) == chk and int(z["members"]) == 4 and np.isfinite(z["p"]).all()
            continue
        start = time.monotonic()
        p = np.array([], dtype=float)
        if len(query):
            model = TabAbaxClassifier(n_estimators=4, model_path=WEIGHT, context_subsample=False, device="cpu",
                                      n_jobs=1, batch_size=1, random_state=441, use_amp=False, use_fa3=False,
                                      allow_auto_download=False)
            model.fit(x.iloc[support], y[support])
            np.testing.assert_array_equal(model.classes_, [0, 1])
            assert model.n_samples_in_ == len(support)
            p = model.predict_proba(x.iloc[query])[:, 1].astype(float)
            assert p.shape == (len(query),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            del model
            gc.collect()
        elapsed = round(time.monotonic() - start, 2)
        tmp = file.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, support=support, query=query, support_ids=ids[support], query_ids=ids[query],
                            p=p, checkpoint=chk, members=4, seconds=elapsed,
                            rss_peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        tmp.replace(file)
        print(tag, arm, len(query), elapsed, flush=True)


def predictions(k):
    tag, _, _, _, query, arms = inputs(k)
    original = probe.CONTROL / f"{tag}_ordinary.npz"
    with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as ctl:
        np.testing.assert_array_equal(ctl["query"], query)
        assert str(ctl["source_hash"]) == digest(original) and str(ctl["device"]) == "cpu"
        assert (int(ctl["members"]) if "members" in ctl else 4) == 4
        t_ord = ctl["p"]
    t_loc, a_loc = (np.full(len(query), np.nan) for _ in range(2))
    for arm, support, q in arms:
        with np.load(FOLDER / f"{tag}_{arm}.npz") as native:
            np.testing.assert_array_equal(native["query"], q)
            np.testing.assert_array_equal(native["support"], support)
            if arm == "ordinary":
                a_ord = native["p"]
                continue
            ix = np.searchsorted(query, q)
            np.testing.assert_array_equal(query[ix], q)
            assert np.isnan(a_loc[ix]).all()
            a_loc[ix] = native["p"]
        with np.load(GEO / f"{tag}_{arm}.npz") as control:
            t_loc[ix] = control["p"]
    assert np.isfinite(a_loc).all() and np.isfinite(t_loc).all()
    return query, t_ord, t_loc, a_ord, a_loc


def summarize(folds):
    ids, y, incumbent, known, later = load_representation()
    ids0, y0, parent, known0, later0 = load_four_member()
    for old, new in ((ids, ids0), (y, y0), (known, known0), (later, later0)):
        np.testing.assert_array_equal(old, new)
    data = []
    for k in folds:
        q, to, tl, ao, al = predictions(k)
        prior, deployed = parent[q], incumbent[q]
        np.testing.assert_array_equal(replay(prior, to, tl, WEIGHT_DELTA, CLIP), deployed)
        updated = replay(prior, ao, al, WEIGHT_DELTA, CLIP)
        li, lto, ltl, lao, lal = (logit(np.clip(v, CLIP, 1 - CLIP)) for v in (deployed, to, tl, ao, al))
        np.testing.assert_allclose(updated, expit(li + WEIGHT_DELTA * ((lal - lao) - (ltl - lto))),
                                   rtol=0, atol=5e-15)
        np.savez_compressed(FOLDER / f"fold{k}_paired.npz", query=q, ids=ids[q], y=y[q], parent=prior,
                            incumbent=deployed, updated=updated, tabicl_ordinary=to, tabicl_local=tl,
                            tababax_ordinary=ao, tababax_local=al)
        data.append((q, to, tl, ao, al, deployed, updated))
    results = {}
    scopes = [(f"fold{k}", [i]) for i, k in enumerate(folds)] + [("combined", range(len(folds)))]
    for label, indices in scopes:
        q, to, tl, ao, al, deployed, updated = (np.concatenate([data[i][j] for i in indices]) for j in range(7))
        assert len(np.unique(q)) == len(q) and known[q].all()
        comparisons = dict(architecture_region=(tl, al), architecture_ordinary=(to, ao),
                           tababax_retrieval=(ao, al), tabicl_retrieval=(to, tl),
                           replace_on_59298023=(deployed, updated))
        results[label] = {name: probe.paired(y[q], a, b) for name, (a, b) in comparisons.items()}
    if len(folds) == 5:
        np.testing.assert_array_equal(np.sort(q), np.flatnonzero(known))
    path = DOC / ("results_all.json" if len(folds) == 5 else "results_pilot.json")
    path.write_text(json.dumps(dict(results=results, folds=folds, members=4, support_per_region=2048, regions=6,
                                    parent_ref="59298023", weight=WEIGHT_DELTA, clip=CLIP), indent=2) + "\n")
    print(json.dumps({k: {n: res["net"] for n, res in v.items()} for k, v in results.items()}), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["fit", "summary"])
    parser.add_argument("--fold", choices=["0", "1", "2", "3", "4", "full"], default="4")
    parser.add_argument("--all-folds", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    FOLDER.mkdir(exist_ok=True)
    DOC.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if args.stage == "fit":
            fit("full" if args.fold == "full" else int(args.fold))
        else:
            summarize([4, 0, 1, 2, 3] if args.all_folds else [4, 0])
