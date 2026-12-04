"""Cover eight within-region populations with one shared TabICL context per parent region."""
from pathlib import Path
import json
import sys

import numpy as np
from sklearn.cluster import KMeans
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as hierarchy
from experiments.tabicl_row_representation_d03.run import estimator
from scored_context_incumbent import ART, load_crossed_region, representation_contexts

OUT = ART / "tabicl_regional_coverage_d04"
REPORT = ROOT / "reports" / OUT.name


def allocate(demand, capacity, total):
    # Highest averages apportionment with hard upper bounds on available examples.
    counts = np.zeros_like(demand)
    for _ in range(total):
        priority = np.where(counts < capacity, demand / (counts + 1), -1.)
        j = np.argmax(priority)
        assert priority[j] > 0
        counts[j] += 1
    assert counts.sum() == total and (counts <= capacity).all()
    return counts


def support_for_region(coords, train, membership):
    mapper = KMeans(n_clusters=8, n_init=10, algorithm="lloyd", random_state=441).fit(coords[membership])
    distances = mapper.transform(coords)
    assignment = distances.argmin(1)
    np.testing.assert_array_equal(assignment[membership], mapper.labels_)
    demand = np.bincount(mapper.labels_, minlength=8)
    capacity = np.bincount(assignment, minlength=8)
    counts = allocate(demand, capacity, 2048)
    selected = []
    for j, count in enumerate(counts):
        available = np.flatnonzero(assignment == j)
        selected.extend(available[np.argsort(distances[available, j], kind="stable")[:count]])
    np.testing.assert_array_equal(np.bincount(assignment[selected], minlength=8), counts)
    rows = np.sort(train[selected])
    assert len(np.unique(rows)) == 2048
    return rows, counts, demand


def forecast(tag, ids, y, q):
    x, truth, roster, train, held, _, old, route, source = hierarchy.inputs(tag)
    for a, b in ((roster, ids), (truth, y), (held, q)):
        np.testing.assert_array_equal(a, b)
    hierarchy.geometry(tag)
    with np.load(hierarchy.OUT / f"{tag}_geometry.npz") as z:
        assert z["source_hash"].item() == source
        np.testing.assert_array_equal(z["train"], train)
        np.testing.assert_array_equal(z["parent"], route)
        coords, parents = z["coords"][:len(train)], z["parent_train"]
    out = np.full(len(q), np.nan)
    stats = []
    for c in range(6):
        path = OUT / f"{tag}_{c}.npz"
        rows, counts, demand = support_for_region(coords, train, parents == c)
        selected = q[route == c]
        if not path.is_file():
            p = np.empty(len(selected))
            if len(selected):
                model = estimator(4, False)
                model.fit(x.iloc[rows], y[rows])
                np.testing.assert_array_equal(model.classes_, [0, 1])
                for i in range(0, len(selected), 256):
                    batch = selected[i:i+256]
                    p[i:i+len(batch)] = model.predict_proba(x.iloc[batch])[:, 1]
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, q=selected, ids=ids[selected], support=ids[rows],
                                labels=y[rows], demand=demand, counts=counts, source=source, p=p)
            tmp.replace(path)
        with np.load(path) as z:
            for key, v in (("q", selected), ("ids", ids[selected]), ("support", ids[rows]),
                           ("labels", y[rows]), ("counts", counts), ("demand", demand)):
                np.testing.assert_array_equal(z[key], v)
            assert z["source"].item() == source
            out[route == c] = z["p"]
        stats.append(dict(old_overlap=len(np.intersect1d(old[c], rows)), counts=counts.tolist(),
                          regional_population=demand.tolist(), queries=len(selected)))
    assert np.isfinite(out).all() and ((out >= 0) & (out <= 1)).all()
    return out, stats


def main():
    torch.set_num_threads(1)
    ids, y, parent, known, late = load_crossed_region()
    contexts = list(representation_contexts(ids, len(y), known))
    report = dict(reference=59326492, folds={},
                  method="Retain the original six learned query assignments and use one four-view TabICL fit for each. In the frozen 32-dimensional geometry, split each regional training population into eight subclusters. Apportion 2048 distinct eligible passengers proportionally to the regional population, subject to availability. For each quota use the nearest passengers among those assigned to that subcenter. The fitted model sees the union and predicts every passenger in the parent region.",
                  gate="Stop after the first two booking-held folds when both native and transferred pooled gains are nonpositive. Require positive native and transferred accuracy over all five folds and a nonnegative late fold or three improved folds before export.")
    predictions = np.full((3, len(y)), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, _, old = contexts[-1 if k == "full" else k]
        new, stats = forecast(tag, ids, y, q)
        p = replay(parent[q], old, new, .5, 1e-7)
        if k == "full":
            report["full"] = stats
            report["changed_vs_59326492"] = int(((p >= .5) != (parent[q] >= .5)).sum())
            freeze(ids[q], parent[q], old, new, p, report, version="rank_first_tabicl_regional_coverage")
            return
        predictions[:, q] = [old, new, p]
        obs = np.isfinite(predictions[2])
        report["folds"][k] = dict(delta=comparison(y[q], parent[q], p), regions=stats)
        report["all"] = comparison(y[obs], parent[:len(y)][obs], predictions[2, obs])
        report["native"] = comparison(y[obs], predictions[0, obs], predictions[1, obs])
        report["later"] = comparison(y[late], parent[:len(y)][late], predictions[2, late])
        net = [report[key]["net"] for key in ("all", "native")]
        stop = k == 0 and max(net) <= 0
        if k == 3:
            np.testing.assert_array_equal(obs, known)
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            stop = min(net) <= 0 or (report["later"]["net"] < 0 and positive < 3)
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(tag, net, report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for folder in (OUT, REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
