"""Calibrate matched-edge retrieval on known fragments with missing counterparts."""

from collections import defaultdict
import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from experiments.booking_party_matching_d06 import pairs
from experiments.booking_soft_partner_d06.marginals import coefficients


def characteristics(affinity, distance):
    n = len(affinity)
    score = affinity - 0.1 * distance
    i, j = linear_sum_assignment(-score)
    best = score[i, j].sum()
    features = []
    for a, b in zip(i, j, strict=True):
        if n == 1:
            weaker = (0.0, 0.0, 0.0)
        else:
            banned = score.copy()
            banned[a, b] = -np.inf
            r, c = linear_sum_assignment(-banned)
            gap = best - banned[r, c].sum()
            assert gap >= -1e-9
            margins = sorted(
                (score[a, b] - banned[a].max(), score[a, b] - banned[:, b].max())
            )
            weaker = (*margins, max(0.0, gap))
        features.append([affinity[a, b], distance[a, b], np.log(n), *weaker])
    return i, j, np.asarray(features)


def calibration(full, left, right, archived):
    keys = np.array(sorted(full))
    split = {
        k: i % 4 for i, k in enumerate(np.random.default_rng(74922).permutation(keys))
    }
    cells = pairs.candidate_cells(full)
    rng = np.random.default_rng(641211)
    sampled, truth, folds = [], [], []
    for fold in range(4):
        other = [k for k in left if split[k] != fold]
        training, _ = pairs.derange(other, left, right, 75209 + fold * 5)
        model = LogisticRegression(C=1.0, max_iter=400).fit(
            training, np.tile([1, 0], len(training) // 2)
        )
        sources = defaultdict(list)
        for k in left:
            if split[k] == fold:
                sources[full[k].home, full[k].side].append(k)
        templates = [
            (a, b, sources[full[a[0]].home, full[a[0]].side]) for a, b in cells
        ]
        templates = [z for z in templates if len(z[2]) >= 2 * len(z[0])]
        for _ in range(180):
            a, b, pool = templates[rng.integers(len(templates))]
            n = len(a)
            originals, decoys = np.split(rng.choice(pool, 2 * n, replace=False), 2)
            partners = rng.permutation(np.where(rng.random(n) < 0.5, originals, decoys))
            data = np.array(
                [pairs.design(left[u], right[v]) for u in originals for v in partners]
            )
            affinity = model.decision_function(data).reshape(n, n)
            i, j, features = characteristics(affinity, np.log1p(abs(a[:, None] - b)))
            sampled.extend(features)
            truth.extend(originals[i] == partners[j])
            folds.extend([fold] * n)
    x, y, folds = np.array(sampled), np.array(truth), np.array(folds)
    held, prior = np.zeros(len(y)), np.zeros(len(y))
    models = {}
    for i in range(4):
        for j in range(i, 4):
            train = ~np.isin(folds, [i, j])
            clf = LogisticRegression(C=1.0, max_iter=500).fit(x[train], y[train])
            models[i, j] = clf
            if i == j:
                held[~train] = clf.predict_proba(x[~train])[:, 1]
                prior[~train] = y[train].mean()
    assert np.all((held > 0) & (held < 1))
    stats = dict(
        held_edges=len(y),
        synthetic_correct=int(y.sum()),
        auc=float(roc_auc_score(y, held)),
        logloss=float(log_loss(y, held)),
        prior_logloss=float(log_loss(y, prior)),
        brier=float(brier_score_loss(y, held)),
        prior_brier=float(brier_score_loss(y, prior)),
    )
    co = coefficients(full, left, right, cells)[:, 0]
    tasks = defaultdict(list)
    strata = defaultdict(list)
    start = 0
    for a, b in cells:
        n = len(a)
        aff = co[start : start + n * n].reshape(n, n)
        start += n * n
        i, j, features = characteristics(aff, np.log1p(abs(a[:, None] - b)))
        for u, v, row in zip(a[i], b[j], features, strict=True):
            assert archived[u] == v and archived[v] == u
            tasks[tuple(sorted((split[u], split[v])))].append((u, v, row))
            strata[full[u].home, full[u].side, n].append((u, v))
    assert start == len(co)
    real = np.full(max(keys) + 1, np.nan)
    for key, examples in tasks.items():
        aa, bb, rows = zip(*examples, strict=True)
        real[list(aa)] = real[list(bb)] = models[key].predict_proba(rows)[:, 1]
    sham = real.copy()
    for group in strata.values():
        a, b = np.asarray(group).T
        sham[a] = sham[b] = rng.permutation(real[a])
    matched = np.array([archived[k] >= 0 for k in keys])
    np.testing.assert_array_equal(np.isfinite(real[keys]), matched)
    stats.update(
        matched_orders=int(matched.sum()),
        quantiles=np.quantile(real[keys[matched]], [0, 0.25, 0.5, 0.75, 1]).tolist(),
    )
    return real, sham, stats
