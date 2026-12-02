"""Repeat the scored four-member Causilo recipe with seed 17771 and average with 441."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from export_fullfit import digest
from run import DESIGN, ROOT, load_manifest, model_factory

SEED = 17771
OUTPUT = ROOT / "artifacts/causilo_seed17771_d02"
REPORT = ROOT / "reports/causilo_seed17771_d02"
REFERENCE = ROOT / "artifacts/causilo_full_d02"
REFERENCE_FIT = ROOT / "artifacts/causilo_fullfit_d02/full_fit_probabilities.csv"


def feed(model_factory_441, x, y, ids, groups, train, query, name, signature):
    assert not np.intersect1d(groups[train], groups[query]).size
    destination = OUTPUT / f"{name}.npz"
    if destination.exists():
        with np.load(destination) as z:
            np.testing.assert_array_equal(z["train"], train)
            np.testing.assert_array_equal(z["ids"], ids[query])
            assert str(z["signature"]) == signature and int(z["seed"]) == SEED
            return z["probability"]
    model = model_factory_441().set_params(random_state=SEED)
    assert model.mode == "default" and model.max_context is None and model.random_state == SEED
    model.fit(x.iloc[train], y[train])
    p = model.predict_proba(x.iloc[query])[:, 1]
    assert p.shape == query.shape and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    tmp = destination.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids[query], train=train, probability=p, seed=SEED, signature=signature)
    tmp.replace(destination)
    print(f"{name}: saved {len(p)} probabilities", flush=True)
    return p


def contrast(truth, baseline, candidate, select):
    original = (baseline[select] > .5) == truth[select]
    new = (candidate[select] > .5) == truth[select]
    return {"rows": len(new), "baseline_accuracy": float(original.mean()), "accuracy": float(new.mean()),
            "repairs": int((new & ~original).sum()), "damage": int((original & ~new).sum())}


def run(part):
    torch.set_num_threads(3)
    OUTPUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    x, y, groups, ids = load_manifest()
    n = len(y)
    data = ROOT / "data/official"
    provenance = {str(path.relative_to(ROOT)): digest(path) for path in (
        data/"train.csv", data/"test.csv", data/"sample_submission.csv", DESIGN/"design.npz",
        Path(__file__).resolve(), Path(__file__).with_name("run.py").resolve(),
        ROOT/"artifacts/causilo_d02/config.json", ROOT/"artifacts/causilo_d02/model.safetensors")}
    settings = {"package": "causilo==1.5.1", "mode": "default", "members": 4, "context": "all eligible",
                "device": "cpu", "seed": SEED, "columns": list(x), "inputs_sha256": provenance}
    signature = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
    factory = model_factory("causilo_full")
    if part == "fullfit":
        train = np.arange(n)
        query = np.arange(n, len(ids))
        assert (len(train), len(query)) == (8693, 4277)
        np.testing.assert_array_equal(pd.read_csv(data/"sample_submission.csv").PassengerId, ids[query])
        old = pd.read_csv(REFERENCE_FIT)
        np.testing.assert_array_equal(ids[query], old.PassengerId)
        assert digest(REFERENCE_FIT) == "ad2336985d9be6b002152e9006bfce8775b4e5c30d8b86152225ab021507df7b"
        baseline = old.probability.to_numpy()
        p = feed(factory, x, y, ids, groups, train, query, part, signature)
        mean = (baseline + p.astype(float)) / 2
        result = {"settings": settings, "signature": signature, "train_rows": len(train), "test_rows": len(query),
                  "seed441_file_sha256": digest(REFERENCE_FIT), "outputs": {}}
        for key, value in {"seed17771": p, "mean_441_17771": mean}.items():
            csv = OUTPUT / f"{key}_fullfit_probabilities.csv"
            sub = OUTPUT / f"{key}_submission.csv"
            pd.DataFrame({"PassengerId":ids[query], "probability":value}).to_csv(csv,index=False)
            pd.DataFrame({"PassengerId":ids[query], "Transported":value>.5}).to_csv(sub,index=False)
            restored = pd.read_csv(sub)
            np.testing.assert_array_equal(restored.PassengerId, ids[query])
            np.testing.assert_array_equal(restored.Transported, value>.5)
            result["outputs"][key] = {"probability_sha256": digest(csv), "submission_sha256": digest(sub),
                                      "test_changes_vs_441": int(((baseline>.5)!=(value>.5)).sum())}
    else:
        with np.load(DESIGN/"design.npz") as des:
            np.testing.assert_array_equal(ids, des["ids"])
            np.testing.assert_array_equal(y, des["y"])
            folds, reserved = des["folds"][0], des["reserved"]
        with np.load(REFERENCE/"aligned.npz") as z:
            np.testing.assert_array_equal(ids,z["ids"])
            baseline = z["causilo_full"]
        p = np.full(len(ids), np.nan)
        for k in range(5):
            train = np.flatnonzero((folds[:n]!=k) & ~reserved[:n])
            query = np.flatnonzero(folds==k)
            with np.load(REFERENCE/f"fold{k}.npz") as previous:
                np.testing.assert_array_equal(previous["train"],train)
                np.testing.assert_array_equal(previous["ids"],ids[query])
            p[query] = feed(factory,x,y,ids,groups,train,query,f"fold{k}",signature)
        assert np.isfinite(p).all()
        with np.load(ROOT/"artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids)
            masks = {"all": np.arange(n), "known": z["known"], "later_known": z["later"], "early_known": z["early"]}
        mean = (baseline+p)/2
        result = {"settings": settings, "signature": signature, "baseline_path":str(REFERENCE.relative_to(ROOT)/"aligned.npz"),
                  "baseline_sha256":digest(REFERENCE/"aligned.npz"), "results":{}}
        for name,values in {"seed17771":p, "mean_441_17771":mean}.items():
            result["results"][name] = {key: contrast(y,baseline[:n],values[:n],sel) for key,sel in masks.items()}
            result["results"][name]["per_fold"] = [contrast(y,baseline[:n],values[:n],folds[:n]==k) for k in range(5)]
        np.savez_compressed(OUTPUT/"aligned.npz",ids=ids,seed441=baseline,seed17771=p,mean_441_17771=mean)
    (REPORT/f"{part}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result.get("results", result.get("outputs"))),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("cv", "fullfit"))
    run(parser.parse_args().part)
