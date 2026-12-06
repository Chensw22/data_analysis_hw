"""A sparse globally optimal booking matching with an explicit unmatched option."""

from collections import defaultdict
from itertools import combinations
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.linear_model import LogisticRegression
from experiments.booking_party_matching_d06 import pairs


def candidates(full):
    local = defaultdict(list)
    family = defaultdict(list)
    for k in sorted(full):
        r = full[k]
        if "?" in (r.home, r.side):
            continue
        local[r.home, r.side].append(k)
        for surname in r.names[1]:
            family[r.home, r.side, surname].append(k)
    edge = set()
    for vals in local.values():
        for i, k in enumerate(vals):
            edge.update((k, x) for x in vals[i + 1 : i + 5])
    for vals in family.values():
        edge.update(combinations(vals, 2))
    return np.asarray(sorted(edge), dtype=int)


def render(full, left, right):
    keys = np.array(sorted(full))
    m = max(keys) + 1
    split = np.zeros(m, int)
    shuffled = np.random.default_rng(74922).permutation(keys)
    split[shuffled] = np.arange(len(keys)) % 4
    edge = candidates(full)
    split_edge = np.sort(split[edge], axis=1)
    design = np.asarray([pairs.design(full[a], full[b]) for a, b in edge])
    affinity = np.full(len(edge), np.nan)
    for i in range(4):
        for j in range(i, 4):
            bank = [k for k in left if split[k] not in (i, j)]
            train, _ = pairs.derange(bank, left, right, 75209 + i * 4 + j)
            clf = LogisticRegression(C=1.0, max_iter=400).fit(
                train, np.tile([1, 0], len(train) // 2)
            )
            select = (split_edge == [i, j]).all(1)
            affinity[select] = clf.decision_function(design[select])
    assert np.isfinite(affinity).all()
    weight = affinity - 0.1 * np.log1p(edge[:, 1] - edge[:, 0]) - np.log(16.0)
    positive = weight > 0
    kept = edge[positive]
    val = weight[positive]
    graph = coo_matrix((np.ones(len(kept)), kept.T), shape=(m, m))
    _, component = connected_components(graph, directed=False)
    which = component[kept[:, 0]]
    real = np.full(m, -1)
    largest = 0
    total = 0.0
    for cell in np.unique(which):
        ix = np.flatnonzero(which == cell)
        a, b = kept[ix].T
        w = val[ix]
        nodes, index = np.unique(np.r_[a, b], return_inverse=True)
        largest = max(largest, len(nodes))
        incidence = coo_matrix(
            (np.ones(2 * len(ix)), (index, np.tile(np.arange(len(ix)), 2))),
            shape=(len(nodes), len(ix)),
        ).tocsr()
        result = milp(
            -w,
            integrality=np.ones(len(ix)),
            bounds=Bounds(0.0, 1.0),
            constraints=LinearConstraint(incidence, 0, 1),
            options={"mip_rel_gap": 0.0},
        )
        assert result.success and result.mip_gap < 1e-8
        yes = result.x > 0.5
        np.testing.assert_allclose(-result.fun, w[yes].sum(), atol=1e-8)
        assert len(np.unique(np.r_[a[yes], b[yes]])) == 2 * int(yes.sum())
        real[a[yes]] = b[yes]
        real[b[yes]] = a[yes]
        total += w[yes].sum()
    perm = np.arange(m)
    strata = defaultdict(list)
    for k in keys:
        strata[full[k].home, full[k].side, (k - 1) // 256].append(k)
    rng = np.random.default_rng(81857)
    for bucket in strata.values():
        perm[bucket] = rng.permutation(bucket)
    sham = np.full_like(real, -1)
    linked = np.flatnonzero(real >= 0)
    sham[perm[linked]] = perm[real[linked]]
    for roster in (real, sham):
        users = np.flatnonzero(roster >= 0)
        np.testing.assert_array_equal(roster[roster[users]], users)
        assert np.all(users != roster[users])
    diag = dict(
        candidates=len(edge),
        positive_edges=len(kept),
        selected=len(linked) // 2,
        components=len(np.unique(which)),
        largest_component_nodes=largest,
        total_weight=float(total),
        cross_old_window_pairs=int(
            ((linked - 1) // 64 != (real[linked] - 1) // 64).sum() // 2
        ),
    )
    return real, sham, diag
