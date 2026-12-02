"""Test whether a clearer nearest-cluster assignment warrants a larger specialist update."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from sklearn.cluster import KMeans
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from scored_context_incumbent import load_cluster
from scored_causilo_incumbent import ART

CAT = ["HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP"]
BILLS = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall", "TotalPaid"]


def distance_matrices(x, train, query):
    numeric = x.drop(columns=CAT).copy()
    numeric[BILLS] = np.log1p(numeric[BILLS])
    filled = SimpleImputer(strategy="median").fit(numeric.iloc[train]).transform(numeric)
    categories = x[CAT].astype("string").fillna("?").to_numpy(str)
    encoded = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(categories[train]).transform(categories)
    fields = np.c_[StandardScaler().fit(filled[train]).transform(filled), numeric.isna().to_numpy(float), encoded]
    model = KMeans(n_clusters=6, random_state=441, n_init=10, algorithm="lloyd").fit(fields[train])
    return model.transform(fields[train]), model.transform(fields[query])


def geometry(x, train, query):
    train_dist, query_dist = distance_matrices(x, train, query)
    ct, cq = train_dist.argmin(1), query_dist.argmin(1)

    def gap(matrix):
        pair = np.partition(matrix**2, 1, axis=1)[:, :2]
        return pair[:, 1] - pair[:, 0]

    train_gap, query_gap = gap(train_dist), gap(query_dist)
    weight = np.empty(len(query))
    for center in range(6):
        reference = np.sort(train_gap[ct == center])
        included = cq == center
        weight[included] = (np.searchsorted(reference, query_gap[included], side="right") + .5) / (len(reference) + 1)
    return train_dist, cq, weight


def run():
    frame, y, groups, ids = load_manifest()
    cross_ids, truth, parent, known, later = load_cluster()
    n = len(y)
    np.testing.assert_array_equal(ids, cross_ids)
    np.testing.assert_array_equal(y, truth)
    root = ART / "causilo_cluster_context_d02"
    with np.load(root / "aligned.npz") as local, np.load(ART / "proposal_rank_first_cluster_context/prediction_packet.npz") as production:
        ordinary = np.r_[local["original"], production["original"]]
        conditional = np.r_[local["conditioned"], production["conditional"]]
        full_source = production["context_train_indices"]
        full_cluster = production["query_cluster"]
    with np.load(DESIGN / "design.npz") as d:
        np.testing.assert_array_equal(ids, d["ids"])
        folds, reserve = d["folds"][0], d["reserved"]
    weight = np.full(len(ids), np.nan)
    for k in (4, 0, 1, 2, 3, -1):
        if k < 0:
            train, query = np.arange(n), np.arange(n, len(ids))
        else:
            train = np.flatnonzero(~reserve[:n] & (folds[:n] != k))
            query = np.flatnonzero(known & (folds[:n] == k))
        assert not np.isin(groups[train], groups[query]).any()
        distance, cluster, weight[query] = geometry(frame, train, query)
        for center in range(6):
            selected = np.sort(train[np.argsort(distance[:, center], kind="stable")[:2048]])
            if k < 0:
                np.testing.assert_array_equal(selected, full_source[center])
            else:
                with np.load(root / f"fold{k}_cluster{center}.npz") as previous:
                    np.testing.assert_array_equal(selected, previous["selected"])
                    np.testing.assert_array_equal(query[cluster == center], previous["ask"])
        if k < 0:
            np.testing.assert_array_equal(cluster, full_cluster)
    delta = logit(conditional.clip(1e-7, 1.-1e-7)) - logit(ordinary.clip(1e-7, 1.-1e-7))
    revised = expit(logit(parent.clip(1e-7, 1.-1e-7)) + (weight-.5) * delta)
    changed = (revised >= .5) != (parent >= .5)
    correct = (revised[:n] >= .5) == y
    scopes = dict(known=known, later=later, **{f"fold{i}": known & (folds[:n] == i) for i in range(5)})
    stats = {tag: dict(fixed=int((mask & changed[:n] & correct).sum()),
                       harmed=int((mask & changed[:n] & ~correct).sum())) for tag, mask in scopes.items()}
    report = dict(reference=59258194, design="Use each query's nearest/runner-up squared-distance gap percentile within "
                  "its training cluster as its specialist weight, replacing the fixed one-half. Refit the six label-free "
                  "centers and verify every production and out-of-booking context and assignment against the original model.",
                  results=stats, test_changes=int(changed[n:].sum()))
    destination = ART / "causilo_cluster_separation_d02.npz"
    np.savez_compressed(destination, ids=ids, weight=weight, delta=delta, revised=revised)
    (ROOT / "reports/causilo_cluster_context_d02/separation.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    with threadpool_limits(3):
        run()
