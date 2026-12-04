"""Match the anchor-label permutation on the observed home planet and sleep state."""
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_class_name_geometry_d04.compare_scored import region_scores
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04 import worker as hierarchy
from experiments.tabicl_label_sensitive_distance_d04.run import normalized_pcs
from experiments.tabicl_nested_reliability_d04.run import native
from experiments.tabicl_row_representation_d03.run import estimator, representations
from scored_context_incumbent import ART, load_label_sensitive

SOURCE = "tabicl_label_sensitive_distance_d04"
OUT = ART / "tabicl_conditioned_shuffle_d04"
REPORT = ROOT / "reports" / OUT.name


def donor_indices(ids, states):
    grouped = defaultdict(list)
    for j in np.argsort(ids, kind="stable"):
        grouped[ids[j][:4]].append(j)
    bookings = [np.asarray(v) for v in grouped.values()]
    cells = defaultdict(list)
    by_size = defaultdict(list)
    for j, rows in enumerate(bookings):
        cells[tuple(states[rows])].append(j)
        by_size[len(rows)].append(j)
    rng = np.random.default_rng(441)
    matched = np.arange(len(bookings))
    for members in cells.values():
        sequence = rng.permutation(members)
        matched[sequence] = np.roll(sequence, 1)

    # Conjugation preserves every permutation cycle, including singleton bookings.
    rename = np.arange(len(bookings))
    for members in by_size.values():
        rename[members] = rng.permutation(members)
    control = np.empty_like(matched)
    control[rename] = rename[matched]
    maps = []
    for donor in (matched, control):
        permutation = np.empty(len(ids), int)
        for j, rows in enumerate(bookings):
            permutation[rows] = bookings[donor[j]]
        np.testing.assert_array_equal(np.sort(permutation), np.arange(len(ids)))
        maps.append(permutation)
    np.testing.assert_array_equal(states[maps[0]], states)
    identity = np.arange(len(ids))
    assert np.sum(maps[0] != identity) == np.sum(maps[1] != identity)
    return np.stack(maps)


def plans(tag, x, y, ids, train, q, anchor, states, source):
    path = OUT / f"{tag}_plan.npz"
    maps = donor_indices(ids[anchor], states[anchor])
    labels = y[anchor]
    if not path.exists():
        hierarchy.geometry(tag)
        with np.load(hierarchy.OUT / f"{tag}_geometry.npz") as geo:
            assert geo["source_hash"].item() == source
            np.testing.assert_array_equal(geo["train"], train)
            np.testing.assert_array_equal(geo["q"], q)
            base = geo["coords"]
        n = len(train)
        base = base / np.sqrt(np.mean(np.sum(base[:n]**2, axis=1)))
        row = np.r_[train, q]
        hidden = []
        for target in (labels, labels[maps[0]], labels[maps[1]]):
            model = estimator(1, "repr")
            model.fit(x.iloc[anchor], target)
            assert model.model_.col_embedder.target_aware
            rep = representations(model, x, row)
            probe = np.linspace(len(row)-1, 0, 17, dtype=int)
            np.testing.assert_allclose(representations(model, x, row[probe]), rep[probe], rtol=2e-4, atol=4e-4)
            hidden.append(rep)
        supports, assignments = [], []
        for displaced in hidden[1:]:
            pc, _ = normalized_pcs(hidden[0] - displaced, n)
            space = np.column_stack([base, pc])
            clustering = KMeans(n_clusters=6, n_init=10, random_state=441).fit(space[:n])
            d = clustering.transform(space[:n])
            supports.append(np.stack([np.sort(train[np.argsort(v, kind="stable")[:2048]]) for v in d.T]))
            assignments.append(clustering.predict(space[n:]))
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, train=train, q=q, anchor=anchor, maps=maps, states=states[anchor],
                            labels=labels, source=source, supports=supports, assignments=assignments)
        temp.replace(path)
    with np.load(path) as z:
        for key, value in (("train", train), ("q", q), ("anchor", anchor), ("maps", maps), ("labels", labels),
                           ("states", states[anchor]), ("source", source)):
            np.testing.assert_array_equal(z[key], value)
        return z["supports"], z["assignments"], maps


def main():
    torch.set_num_threads(1)
    ids, y, best, known, later = load_label_sensitive()
    raw = pd.concat([pd.read_csv(ROOT / f"data/raw/{split}.csv", usecols=["PassengerId","HomePlanet","CryoSleep"])
                     for split in ("train","test")], ignore_index=True)
    np.testing.assert_array_equal(raw.PassengerId, ids)
    states = (raw.HomePlanet.fillna("?") + "/" + raw.CryoSleep.map({True:"S",False:"A"}).fillna("?")).to_numpy(str)
    n = len(y)
    oof = np.full((3, n), np.nan)
    report = dict(reference=59334900, folds={},
                  method="Permute entire outcome vectors among the 2048 anchor passengers' bookings with identical ordered lists of observed home planets and sleep states. Under a matched control randomly rename the bookings within each size before applying the same permutation cycles. For both arms build six regions from the original PCs and true-minus-displaced row representation PCs. Fit four native members on 2048 training passengers. Replace the scored region term at its original quarter coefficient.",
                  gate="Stop at two folds if neither overall nor native accuracy improves over 59334900 or its regional expert. At five folds require positive transferred accuracy against both 59334900 and the equally displaced control, with either a nonnegative late fold or three positive folds.")
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        tag = "full" if full else f"fold{k}"
        x, truth, roster, train, q, anchor, _, _, source = hierarchy.inputs(tag)
        np.testing.assert_array_equal(ids, roster)
        np.testing.assert_array_equal(y, truth)
        supports, routes, maps = plans(tag, x, y, ids, train, q, anchor, states, source)
        old = region_scores(SOURCE, tag, 0, ids, y, q)
        out = np.full((1 if full else 2, len(q)), np.nan)
        for arm in range(len(out)):
            for c,s in enumerate(supports[arm]):
                assert len(np.unique(s)) == 2048 and np.isin(s,train).all()
                mask = routes[arm] == c
                out[arm,mask] = native(OUT / f"{tag}_{arm}_{c}.npz", x,y,ids,s,q[mask])
        assert np.isfinite(out).all()
        updated = replay(best[q], old, out[0], .25, 1e-7)
        if full:
            report["changed_vs_59334900"] = int(((updated >= .5) != (best[q] >= .5)).sum())
            freeze(ids[q], best[q], old, out[0], updated, report, version="rank_first_conditioned_label_displacement", weight=.25)
            return
        oof[:,q] = [updated, replay(best[q], old, out[1], .25, 1e-7), out[0]]
        obs = np.isfinite(oof[0])
        report["folds"][k] = dict(delta=comparison(y[q],best[q],updated), native=comparison(y[q],old,out[0]),
                                  reassigned_passengers=int((maps[0] != np.arange(len(anchor))).sum()),
                                  label_changes=[int((y[anchor][m] != y[anchor]).sum()) for m in maps],
                                  placebo_state_changes=int((states[anchor][maps[1]] != states[anchor]).sum()))
        report["all"] = comparison(y[obs],best[:n][obs],oof[0,obs])
        report["control"] = comparison(y[obs],oof[1,obs],oof[0,obs])
        report["later"] = comparison(y[later],best[:n][later],oof[0,later])
        native_net = sum(f["native"]["net"] for f in report["folds"].values())
        delta = report["all"]["net"]
        stop = k == 0 and max(delta,native_net) <= 0
        if k == 3:
            np.testing.assert_array_equal(obs, known)
            positive = sum(f["delta"]["net"] > 0 for f in report["folds"].values())
            stop = min(delta,report["control"]["net"]) <= 0 or (report["later"]["net"] < 0 and positive < 3)
        report["status"] = "retired" if stop else ("eligible" if k == 3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,delta,native_net,report["control"]["net"],report["status"],flush=True)
        if stop:
            return


if __name__ == "__main__":
    for directory in (OUT, REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
