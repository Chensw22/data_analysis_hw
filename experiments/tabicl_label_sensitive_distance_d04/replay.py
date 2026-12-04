"""Replay the two retrieval arms from fitted probability packets without loading TabICL."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, representation_contexts

STUDY = "tabicl_label_sensitive_distance_d04"
EXPORT = "proposal_rank_first_label_sensitive_retrieval"


def reconstruct():
    ids, y, parent, known, later = load_crossed_region()
    n = len(y)
    all_scores = np.full(len(ids), np.nan)
    controls = np.full(n, np.nan)
    hashes = {}
    for k, (q, _, original) in enumerate(representation_contexts(ids, n, known)):
        full = k == 5
        tag = "full" if full else f"fold{k}"
        directory = ART / STUDY
        plan = directory / f"{tag}_geometry.npz"
        hashes[plan.name] = sha256(plan)
        with np.load(plan) as z:
            np.testing.assert_array_equal(z["q"], q)
            np.testing.assert_array_equal(z["labels"][0], y[z["anchor"]])
            supports, routes, train = z["supports"], z["assignments"], z["train"]
            assert z["source"].item() == sha256(ART / "tabicl_row_representation_d03" / plan.name)
        group = np.array([s[:4] for s in ids])
        assert not np.isin(group[q], group[train]).any()
        for i, arm in enumerate(("true",) if full else ("true", "permuted")):
            assigned = routes[i]
            assert ((assigned >= 0) & (assigned < 6)).all()
            native = np.full(len(q), np.nan)
            for c, s in enumerate(supports[i]):
                assert len(np.unique(s)) == 2048 and np.isin(s, train).all()
                path = directory / f"{tag}_{arm}{c}.npz"
                hashes[path.name] = sha256(path)
                mask = assigned == c
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["training"], ids[s])
                    np.testing.assert_array_equal(z["labels"], y[s])
                    np.testing.assert_array_equal(z["ids"], ids[q[mask]])
                    native[mask] = z["p"]
            assert np.isfinite(native).all()
            scores = replay(parent[q], original, native, .25, 1e-7)
            if i == 0:
                all_scores[q] = scores
            else:
                controls[q] = scores
            if full:
                packet = ART / EXPORT / "prediction_packet.npz"
                with np.load(packet) as z:
                    for name, value in (("ids", ids[q]), ("parent", parent[q]), ("old", original),
                                        ("new", native), ("weight", .25), ("clip", 1e-7)):
                        np.testing.assert_array_equal(z[name], value)
                hashes[packet.name] = sha256(packet)
    np.testing.assert_array_equal(np.isfinite(all_scores[:n]), known)
    np.testing.assert_array_equal(np.isfinite(controls), known)
    assert np.isfinite(all_scores[n:]).all()
    results = json.loads((ROOT / "reports" / STUDY / "results.json").read_text())
    for key, rows, baseline in (("all", known, parent[:n]), ("control", known, controls),
                                ("late", later, parent[:n])):
        assert comparison(y[rows], baseline[rows], all_scores[:n][rows]) == results[key]
    return ids, y, all_scores, known, later, hashes


if __name__ == "__main__":
    import pandas as pd
    ids, y, scores, known, later, hashes = reconstruct()
    csv = ART / EXPORT / "submission.csv"
    submitted = pd.read_csv(csv)
    np.testing.assert_array_equal(submitted.PassengerId, ids[len(y):])
    np.testing.assert_array_equal(submitted.Transported, scores[len(y):] >= .5)
    record = dict(source_sha256=hashes, csv_sha256=sha256(csv), held_rows=int(known.sum()),
                  held_correct=int(((scores[:len(y)][known] >= .5) == y[known]).sum()),
                  verified_test_rows=len(submitted))
    (ROOT / "reports" / STUDY / "replay.json").write_text(json.dumps(record, indent=2)+"\n")
    print(record["held_correct"], record["verified_test_rows"], record["csv_sha256"])
