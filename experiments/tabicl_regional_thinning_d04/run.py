"""Represent the nearest 4,096 passengers with a geometry-balanced half sample."""
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region, representation_contexts

NAME = "tabicl_regional_thinning_d04"
OUT = ART / NAME
REPORT = ROOT / "reports" / NAME
GEOMETRY = ART / "tabicl_hierarchical_regions_d04"
VERSION = "rank_first_tabicl_thinned_local_support"


def thin(coords, seed):
    # Recursive median splits produce 2,048 pairs. Only the coordinates enter
    # the pairing and the choice of representative from each pair.
    groups = np.arange(len(coords))[None, :]
    assert len(coords) == 4096
    while groups.shape[1] > 2:
        points = coords[groups]
        directions = points.var(axis=1).argmax(axis=1)
        projected = points[np.arange(len(groups))[:, None], np.arange(groups.shape[1]), directions[:, None]]
        order = projected.argsort(axis=1, kind="stable")
        groups = np.take_along_axis(groups, order, axis=1).reshape(-1, groups.shape[1] // 2)
    rng = np.random.default_rng(seed)
    draw = rng.integers(len(coords), size=(2, 1024))
    bandwidth = np.median(np.linalg.norm(coords[draw[0]] - coords[draw[1]], axis=1))
    assert bandwidth > 0
    omega = rng.normal(size=(coords.shape[1], 128)) / bandwidth
    phases = rng.uniform(0, 2*np.pi, size=128)
    phi = np.cos(coords @ omega + phases)
    pairs = groups[rng.permutation(len(groups))]
    target_error = np.zeros(phi.shape[1])
    selected = []
    for left, right in pairs:
        difference = (phi[left] - phi[right]) / 2
        choose_left = difference @ target_error <= 0
        selected.append(left if choose_left else right)
        target_error += difference if choose_left else -difference
    selected = np.asarray(selected)
    placebo = rng.choice(len(coords), 2048, replace=False)
    assert len(np.unique(selected)) == len(selected) == len(placebo) == 2048
    discrepancy = lambda idx: float(np.linalg.norm(phi[idx].mean(axis=0) - phi.mean(axis=0)))
    return selected, placebo, np.array([discrepancy(selected), discrepancy(placebo)])


def worker(tag):
    import gc
    import torch
    from experiments.tabicl_hierarchical_regions_d04.worker import geometry, inputs
    from experiments.tabicl_row_representation_d03.run import estimator
    torch.set_num_threads(1)
    geometry(tag)
    x, y, ids, train, q, _, original, route, source_hash = inputs(tag)
    with np.load(GEOMETRY / f"{tag}_geometry.npz") as geo:
        assert geo["source_hash"].item() == source_hash
        np.testing.assert_array_equal(geo["parent"], route)
        coords = geo["coords"][:len(train)]
        memberships = geo["parent_train"]
    for c in range(6):
        path = OUT / f"{tag}_{c}.npz"
        if path.exists():
            continue
        center = coords[memberships == c].mean(axis=0)
        ranked = np.argsort(np.linalg.norm(coords-center, axis=1), kind="stable")[:4096]
        np.testing.assert_array_equal(np.sort(train[ranked[:2048]]), original[c])
        a, b, discrepancy = thin(coords[ranked], 441+c)
        supports = np.sort(train[ranked[np.stack([a, b])]], axis=1)
        seen = q[route == c]
        predictions = []
        for support in supports:
            p = np.empty(len(seen))
            if len(seen):
                model = estimator(4, False)
                model.fit(x.iloc[support], y[support])
                for start in range(0, len(seen), 256):
                    part = seen[start:start+256]
                    p[start:start+len(part)] = model.predict_proba(x.iloc[part])[:, 1]
                del model
                gc.collect()
            predictions.append(p)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, q=seen, ids=ids[seen], support=ids[supports], p=predictions,
                            discrepancy=discrepancy, source_hash=source_hash)
        tmp.replace(path)


def main():
    ids, y, champion, known, late = load_crossed_region()
    base_ids, labels, base, _, _ = load_eight_region()
    np.testing.assert_array_equal(base_ids, ids)
    np.testing.assert_array_equal(labels, y)
    contexts = list(representation_contexts(ids, len(y), known))
    report = dict(reference=59326492, folds={}, method="Within each fixed native region select 2048 representatives of its nearest 4096 training passengers. Recursively split 32-PC coordinates at their median to make pairs and choose one member per pair to match the wide pool in a 128-coordinate random Fourier map. Pool its native probability equally with the original expert. Compare with a uniform half sample from the same 4096 before scoring.", gate="After folds 4 and 0 retire if the pooled forecast fails to beat both the champion and the uniform alternative in correct predictions. Require both improvements over five folds to export.")
    observed = np.full((len(y), 2), np.nan)
    for key in (4, 0, 1, 2, 3, "full"):
        tag = "full" if key == "full" else f"fold{key}"
        q, ordinary, original = contexts[-1 if key == "full" else key]
        if any(not (OUT/f"{tag}_{c}.npz").exists() for c in range(6)):
            subprocess.run([str(ROOT/".venv-tabpfn/bin/python"), "-Bu", __file__, tag], check=True)
        experts = np.full((len(q), 2), np.nan)
        errors = []
        src = ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz"
        with np.load(src) as geom:
            route = geom["assign"]
        for c in range(6):
            mask = route == c
            with np.load(OUT/f"{tag}_{c}.npz") as z:
                assert z["source_hash"].item() == sha256(src)
                np.testing.assert_array_equal(z["ids"], ids[q[mask]])
                experts[mask] = z["p"].T
                errors.append(z["discrepancy"].tolist())
        assert np.isfinite(experts).all()
        np.testing.assert_array_equal(champion[q], replay(base[q], ordinary, original, .5, 1e-7))
        regional = (experts + original[:, None]) / 2
        scores = replay(base[q, None], ordinary[:, None], regional, .5, 1e-7)
        if key == "full":
            report["changed_vs_59326492"] = int(((scores[:, 0]>=.5)!=(champion[q]>=.5)).sum())
            freeze(ids[q], base[q], ordinary, regional[:, 0], scores[:, 0], report, version=VERSION)
            return
        observed[q] = scores
        report["folds"][key] = dict(versus_champion=comparison(y[q], champion[q], scores[:,0]),
                                    versus_uniform=comparison(y[q], scores[:,1], scores[:,0]),
                                    map_discrepancies=errors)
        has = np.isfinite(observed[:,0])
        report["champion"] = comparison(y[has], champion[:len(y)][has], observed[has,0])
        report["uniform"] = comparison(y[has], observed[has,1], observed[has,0])
        report["later"] = comparison(y[late], champion[:len(y)][late], observed[late,0])
        if key == 3:
            np.testing.assert_array_equal(has, known)
        stop = key in (0,3) and min(report[m]["net"] for m in ("champion","uniform")) <= 0
        report["status"] = "retired" if stop else ("eligible" if key==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report, indent=2)+"\n")
        print(tag, report["champion"]["net"], report["uniform"]["net"], report["status"], flush=True)
        if stop:
            return


if __name__ == "__main__":
    for directory in (OUT, REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        if len(sys.argv) == 2:
            worker(sys.argv[1])
        else:
            main()
