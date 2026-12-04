"""Average two learned distance functions that differ only in the names of the binary classes."""
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as hierarchy
from experiments.tabicl_label_sensitive_distance_d04.run import normalized_pcs
from experiments.tabicl_nested_reliability_d04.run import native
from experiments.tabicl_row_representation_d03.run import estimator, representations
from scored_context_incumbent import ART, load_crossed_region, representation_contexts

OUT = ART / "tabicl_class_name_geometry_d04"
REPORT = ROOT / "reports" / OUT.name


def geometric_plan(tag, x, y, train, q, anchor, source):
    path = OUT / f"{tag}_plan.npz"
    reverse_labels = 1 - y[anchor].astype(int)
    if not path.exists():
        hierarchy.geometry(tag)
        with np.load(hierarchy.OUT / f"{tag}_geometry.npz") as orig:
            np.testing.assert_array_equal(orig["train"], train)
            np.testing.assert_array_equal(orig["q"], q)
            assert orig["source_hash"].item() == source
            first = orig["coords"]
        n = len(train)
        first = first / np.sqrt(np.mean(np.sum(first[:n]**2, axis=1)))
        model = estimator(1, "repr")
        model.fit(x.iloc[anchor], reverse_labels)
        np.testing.assert_array_equal(model.classes_, [0, 1])
        all_rows = np.r_[train, q]
        hidden = representations(model, x, all_rows)
        probe = np.linspace(len(all_rows)-1, 0, 29, dtype=int)
        repeated = representations(model, x, all_rows[probe])
        np.testing.assert_allclose(repeated, hidden[probe], rtol=2e-4, atol=4e-4)
        reverse, _ = normalized_pcs(hidden, n)

        joint = np.column_stack([first, reverse]) / np.sqrt(2.)
        a, b = probe, probe[::-1]
        def distance(z):
            return np.sum((z[a] - z[b])**2, axis=1)
        np.testing.assert_allclose(distance(joint), (distance(first) + distance(reverse)) / 2)
        supports, assignments = [], []
        for coords in (joint, reverse):
            regions = KMeans(n_clusters=6, n_init=10, random_state=441).fit(coords[:n])
            d = regions.transform(coords[:n])
            supports.append(np.stack([np.sort(train[np.argsort(v, kind="stable")[:2048]]) for v in d.T]))
            assignments.append(regions.predict(coords[n:]))
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, train=train, q=q, anchor=anchor, reversed_y=reverse_labels, source=source,
                            supports=supports, assignments=assignments,
                            distance_change=np.mean(abs(distance(first) - distance(reverse))))
        temp.replace(path)
    with np.load(path) as z:
        for key, value in (("train", train), ("q", q), ("anchor", anchor),
                           ("reversed_y", reverse_labels), ("source", source)):
            np.testing.assert_array_equal(z[key], value)
        return z["supports"], z["assignments"], float(z["distance_change"])


def forecast(tag, ids, y, q, full):
    x, truth, roster, train, held, anchor, _, _, source = hierarchy.inputs(tag)
    for left, right in ((roster, ids), (truth, y), (held, q)):
        np.testing.assert_array_equal(left, right)
    supports, routes, change = geometric_plan(tag, x, y, train, q, anchor, source)
    out = np.full((1 if full else 2, len(q)), np.nan)
    for arm in range(len(out)):
        for c, s in enumerate(supports[arm]):
            assert len(np.unique(s)) == 2048 and np.isin(s, train).all()
            mask = routes[arm] == c
            out[arm, mask] = native(OUT / f"{tag}_{arm}_{c}.npz", x, y, ids, s, q[mask])
    assert np.isfinite(out).all()
    return out, change


def main():
    torch.set_num_threads(1)
    ids, y, parent, known, late = load_crossed_region()
    n = len(y)
    contexts = list(representation_contexts(ids, n, known))
    oof = np.full((5, n), np.nan)
    report = dict(reference=59326492, folds={},
                  method="Keep anchor features and outcomes fixed. Encode passengers under both possible binary outcome names. Learn and normalize 32 training PCs independently in each encoding. Average the two squared distances and use the resulting metric to choose regional support. Compare against both single encodings. Every downstream expert is trained with the original labels and the same four native views. Transfer a quarter of the regional log odds difference to the scored parent.",
                  gate="At two folds stop if neither native nor transferred accuracy improves over the original. At five folds require positive native and transferred gains over the original, at least as many transferred correct answers as reversal alone, plus a nonnegative late gain or three positive folds.")
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        tag = "full" if full else f"fold{k}"
        q, _, previous = contexts[-1 if full else k]
        forecasts, change = forecast(tag, ids, y, q, full)
        candidate = replay(parent[q], previous, forecasts[0], .25, 1e-7)
        if full:
            report["changed_vs_59326492"] = int(((parent[q] >= .5) != (candidate >= .5)).sum())
            freeze(ids[q], parent[q], previous, forecasts[0], candidate, report,
                   version="rank_first_class_name_invariant_geometry", weight=.25)
            return
        opposite = replay(parent[q], previous, forecasts[1], .25, 1e-7)
        oof[:, q] = [candidate, forecasts[0], previous, opposite, forecasts[1]]
        obs = np.isfinite(oof[0])
        report["folds"][k] = dict(delta=comparison(y[q], parent[q], candidate),
                                  label_name_effect_on_normalized_distance=change)
        report["pooled"] = comparison(y[obs], parent[:n][obs], oof[0, obs])
        report["native"] = comparison(y[obs], oof[2, obs], oof[1, obs])
        report["over_reverse"] = comparison(y[obs], oof[3, obs], oof[0, obs])
        report["native_over_reverse"] = comparison(y[obs], oof[4, obs], oof[1, obs])
        report["later"] = comparison(y[late], parent[:n][late], oof[0, late])
        primary = [report[key]["net"] for key in ("pooled", "native")]
        stop = k == 0 and max(primary) <= 0
        if k == 3:
            np.testing.assert_array_equal(obs, known)
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            stop = (min(primary) <= 0 or report["over_reverse"]["net"] < 0
                    or (report["later"]["net"] < 0 and positive < 3))
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2)+"\n")
        print(tag, primary, report["over_reverse"]["net"], report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for directory in (OUT, REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
