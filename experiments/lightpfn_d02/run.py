"""Compare a frozen tabular foundation model with the archived booking-disjoint references."""

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DESIGN = ROOT / "artifacts/dec02_three_action_repair_policy"


def model_factory(model_name):
    family = model_name.removesuffix("_full")
    release = ROOT / "artifacts" / f"{family}_d02"
    sys.path.insert(0, str(release / "packages"))
    if model_name == "lightpfn":
        from lightpfn import LightPFNClassifier
        weights = release / "weights/model.safetensors"
        digest = "9a51d4bcbb3cc2a5f007e8bf4d511edc5daa958bd6204afa43432d18e8d84f5f"
        def classifier():
            return LightPFNClassifier(checkpoint=str(weights), device="cpu", n_estimators=2, max_context=4096,
                                      chunk_rows=256, n_threads=3, random_state=441, precision="fp32")
    elif family == "causilo":
        from causilo import CausiloClassifier
        weights = release / "model.safetensors"
        digest = "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
        settings = dict(mode="light", max_context=2048) if model_name == "causilo" else dict(mode="default")
        def classifier():
            return CausiloClassifier(checkpoint_path=weights, device="cpu", random_state=441, **settings)
    else:
        raise ValueError(model_name)
    with weights.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == digest
    return classifier


def load_manifest():
    frames = [pd.read_csv(ROOT / "data/official" / f"{part}.csv") for part in ("train", "test")]
    y = frames[0].pop("Transported").to_numpy(int)
    manifest = pd.concat(frames, ignore_index=True)
    groups = manifest.PassengerId.str[:4].astype(int).to_numpy()
    x = manifest.drop(columns=["PassengerId", "Name", "Cabin"]).copy()
    x[["Deck", "CabinNumber", "Side"]] = manifest.Cabin.str.split("/", expand=True)
    x["CabinNumber"] = pd.to_numeric(x.CabinNumber)
    x["BookingSize"] = manifest.groupby(groups).PassengerId.transform("size")
    x["TotalPaid"] = x[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].sum(axis=1, min_count=5)
    for name in ("HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP"):
        x[name] = x[name].astype("string")
    return x, y, groups, manifest.PassengerId.to_numpy(str)


def run(model_name):
    import torch

    classifier = model_factory(model_name)
    outdir = ROOT / "artifacts" / f"{model_name}_d02"
    outdir.mkdir(exist_ok=True)
    x, y, groups, roster_ids = load_manifest()
    with np.load(DESIGN / "design.npz") as design:
        ids = design["ids"]
        np.testing.assert_array_equal(ids, roster_ids)
        np.testing.assert_array_equal(y, design["y"])
        np.testing.assert_array_equal(groups, design["group"])
        folds, reserved = design["folds"], design["reserved"]
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as archive:
        np.testing.assert_array_equal(ids, archive["ids"])
        np.testing.assert_array_equal(y, archive["y"])
        parent = archive["parent"][:len(y)]
        known, later = archive["known"], archive["later"]
    torch.set_num_threads(3)
    tag = "reserved-raw-80971"
    out = np.full(len(ids), np.nan)
    ref = np.full(len(ids), np.nan)
    for k in range(5):
        with np.load(DESIGN / f"{tag}_{k}_references.npz") as z:
            t, q = z["train"], z["query"]
            np.testing.assert_array_equal(t, np.flatnonzero((folds[0,:len(y)] != k) & ~reserved[:len(y)]))
            np.testing.assert_array_equal(q, np.flatnonzero(folds[0] == k))
            np.testing.assert_array_equal(y[t], z["y_train"])
            np.testing.assert_array_equal(ids, z["ids"])
            assert not np.intersect1d(groups[t], groups[q]).size
            ref[q] = z["query_scores"].mean(1)
        path = outdir / f"fold{k}.npz"
        if path.is_file():
            with np.load(path) as done:
                np.testing.assert_array_equal(done["ids"], ids[q])
                np.testing.assert_array_equal(done["train"], t)
                out[q] = done["p"]
            continue
        start = time.monotonic()
        model = classifier()
        model.fit(x.iloc[t], y[t])
        out[q] = model.predict_proba(x.iloc[q])[:, 1]
        np.savez_compressed(path, ids=ids[q], train=t, p=out[q])
        labelled = q[q<len(y)]
        print(f"Fold {k} finished in {time.monotonic()-start:.1f}s, accuracy {np.mean((out[labelled]>.5)==y[labelled]):.5f}",flush=True)
    assert np.isfinite(out).all() and np.isfinite(ref).all()
    rows = np.arange(len(y))
    stats = {}
    for pop, selected in {"all": rows, "held_orders": rows[reserved[:len(y)]], "known": rows[known], "later_known": rows[later]}.items():
        stats[pop] = {}
        for name, prob in {"reference": ref, model_name: out, "half_mix": (ref+out)/2}.items():
            b = prob[selected] > .5
            target = y[selected]
            valid = known[selected]
            stats[pop][name] = {"rows":len(selected), "accuracy":float(np.mean(b==target)),
                                "comparable_with_public_parent":int(valid.sum()),
                                "rescued_vs_public_parent":int(np.sum(valid&(b==target)&(parent[selected]!=target))),
                                "damaged_vs_public_parent":int(np.sum(valid&(b!=target)&(parent[selected]==target)))}
    np.savez_compressed(outdir/"aligned.npz",ids=ids,reference=ref,**{model_name:out})
    report=ROOT/"reports"/f"{model_name}_d02"
    report.mkdir(exist_ok=True)
    (report/"results.json").write_text(json.dumps(stats,indent=2)+"\n")
    print(json.dumps(stats),flush=True)


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv)>1 else "lightpfn")
