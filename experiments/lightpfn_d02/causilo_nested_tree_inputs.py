"""Add two nested out-of-booking tree probabilities to the 15 released Causilo input fields."""
import argparse
import hashlib
import json
import time

import numpy as np
import torch

from causilo_manifest_context import compare
from run import DESIGN, ROOT, load_manifest, model_factory


def run(mode):
    family = "causilo" if mode == "light" else "causilo_full"
    make = model_factory(family)
    folder = ROOT / "artifacts" / f"causilo_nested_tree_{mode}_d02"
    folder.mkdir(exist_ok=True)
    x, y, group, ids = load_manifest()
    y = y.astype(bool)
    assert len(x.columns) == 15
    target_size = len(y)
    with np.load(DESIGN / "design.npz") as z:
        for key, expected in [("ids", ids), ("y", y), ("group", group)]:
            np.testing.assert_array_equal(z[key], expected)
        fold = z["folds"][0]
        reserved = z["reserved"]
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["y"], y)
        champion, later, known = z["parent"], z["later"], z["known"]
    torch.set_num_threads(3)
    advanced, plain, trees = [np.full(len(ids), np.nan) for _ in range(3)]
    for k in range(5):
        source = DESIGN / f"reserved-raw-80971_{k}_references.npz"
        with source.open("rb") as src:
            source_hash = hashlib.file_digest(src, "sha256").hexdigest()
        with np.load(source) as z:
            t, q, bank, train_prob, query_prob = [z[k] for k in ("train", "query", "bank", "train_scores", "query_scores")]
            np.testing.assert_array_equal(t, np.flatnonzero(~reserved[:target_size] & (fold[:target_size] != k)))
            np.testing.assert_array_equal(q, np.flatnonzero(fold == k))
            np.testing.assert_array_equal(z["ids"], ids)
            np.testing.assert_array_equal(z["y_train"], y[t])
        assert not np.isin(group[t], group[q]).any() and not reserved[t].any() and not later[t].any()
        assert train_prob.shape == (len(t), 2) and query_prob.shape == (len(q), 2)
        assert np.isfinite(train_prob).all() and np.isfinite(query_prob).all()
        np.testing.assert_array_equal(np.unique(bank[t]), np.arange(3))
        for h in range(3):
            grow, held = t[bank[t] != h], t[bank[t] == h]
            assert not np.isin(group[grow], group[np.r_[held, q]]).any()
        with np.load(ROOT / "artifacts" / f"{family}_d02" / f"fold{k}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["train"], t)
            plain[q] = z["p"]
        trees[q] = query_prob.mean(1)
        output = folder / f"fold{k}.npz"
        if output.exists():
            with np.load(output) as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                np.testing.assert_array_equal(z["train"], t)
                assert z["source_hash"].item() == source_hash
                advanced[q] = z["p"]
        else:
            started = time.monotonic()
            features = ["TreeLightGBM", "TreeCatBoost"]
            train, ask = x.iloc[t].copy(), x.iloc[q].copy()
            train[features], ask[features] = train_prob, query_prob
            classifier = make()
            classifier.fit(train, y[t].astype(int))
            advanced[q] = classifier.predict_proba(ask)[:, 1]
            np.savez_compressed(output, ids=ids[q], train=t, source_hash=source_hash, p=advanced[q])
            print(mode, k, round(time.monotonic() - started, 1), flush=True)
    assert np.isfinite(advanced).all()
    controls = dict(plain=plain, tree_mean=trees, equal_vote=(plain + trees) / 2,
                    tree_inputs=advanced)
    report = {"mode": mode, "seed": 441, "reference": 59199611,
              "design": "Both added columns come from the original inner three-way booking-disjoint predictions. "
                        "The equal vote uses the identical archived Causilo and tree information as an external average.",
              "strata": {}}
    for name, mask in {"all": np.ones(target_size, bool), "known": known, "later": later}.items():
        report["strata"][name] = {}
        for control, scores in controls.items():
            decision = scores >= .5
            results = {"rows": int(mask.sum()), "correct": int(((decision[:target_size] == y) & mask).sum()),
                       "versus_plain": compare(decision, plain >= .5, y, mask),
                       "versus_equal_vote": compare(decision, controls["equal_vote"] >= .5, y, mask),
                       "versus_public_parent": compare(decision, champion, y, mask & known)}
            report["strata"][name][control] = results
    aligned = folder / "aligned.npz"
    np.savez_compressed(aligned, ids=ids, **controls)
    output = ROOT / "reports" / f"causilo_nested_tree_{mode}_d02"
    output.mkdir(exist_ok=True)
    (output / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["strata"]["known"]["tree_inputs"]), flush=True)
    print(json.dumps(report["strata"]["later"]["tree_inputs"]), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["light", "default"], nargs="?", default="light")
    run(parser.parse_args().mode)
