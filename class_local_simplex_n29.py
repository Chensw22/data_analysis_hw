"""Test if combinations of nearby same-outcome passengers explain otherwise unreached mistakes."""
import json

import numpy as np
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import data
from paired_view_interactions_n28 import matrices


def simplex(values):
    sorted_values = np.sort(values, axis=1)[:, ::-1]
    cut = (np.cumsum(sorted_values, axis=1) - 1) / np.arange(1, values.shape[1] + 1)
    level = np.max(cut, axis=1)
    return np.maximum(values - level[:, None], 0)


def distances(offset):
    gram = offset @ offset.transpose(0, 2, 1)
    squared = np.diagonal(gram, axis1=1, axis2=2)
    # Penalize mixing distant observations to interpolate unrelated profiles.
    penalty = .15 * squared
    step = 1 / (2 * np.max(np.abs(gram).sum(2), axis=1, keepdims=True)).clip(1e-10)
    w = np.full(squared.shape, 1 / squared.shape[1])
    momentum = w.copy()
    for i in range(45):
        derivative = 2 * np.einsum('nij,nj->ni', gram, momentum) + penalty
        updated = simplex(momentum - step * derivative)
        momentum = updated + i / (i + 3) * (updated - w)
        w = updated
    np.testing.assert_allclose(w.sum(1), 1., atol=1e-8)
    residual = np.einsum('ni,nij,nj->n', w, gram, w) + (w * penalty).sum(1)
    return np.column_stack([squared[:, 0], squared.mean(1), residual.clip(0)])


def fit_blocks(views, labels, t, q):
    transformed = []
    for view in views:
        # Normalize each source by its average squared inter-passenger distance.
        denom = np.sqrt(2 * view[t].var(0).sum()).clip(1.e-6)
        transformed.append(view / denom)
    x = np.ascontiguousarray(np.column_stack(transformed))
    per_class = []
    for cls in (False, True):
        sample = x[t[labels[t] == cls]]
        nn = NearestNeighbors(n_neighbors=16, algorithm='brute', n_jobs=1).fit(sample)
        indices = nn.kneighbors(x[q], return_distance=False)
        vals = []
        for start in range(0, len(q), 128):
            rows = indices[start:start + 128]
            delta = sample[rows] - x[q[start:start + len(rows)], None, :]
            vals.append(np.stack([distances(delta[:, :k]) for k in (6, 16)], axis=1))
        per_class.append(np.concatenate(vals))
    return np.log((per_class[0] + 1.e-6) / (per_class[1] + 1.e-6))


def decisions(values, b):
    orient = values * np.where(b, -1., 1.)[:, None, None]
    one, mean, hull = (orient[:, :, j] for j in range(3))
    different = (hull > 1.e-8).all(1)
    return dict(hull=different, same_neighbors=different & (mean > 0).all(1),
                new_over_nearest=different & (one <= 1.e-8).all(1),
                new_over_both=different & (one <= 1.e-8).all(1) & (mean <= 1.e-8).all(1))


def run():
    frame, y, g, ids, folds, _, parent, masks, _ = data()
    n = len(y)
    views = matrices(frame)
    report, cache = {}, {}
    for tag, fold in folds.items():
        raw = np.empty((len(frame), 2, 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(frame))
            assert not np.isin(g[t], frame.PassengerId.iloc[q].str[:4]).any()
            if k == 8 and tag == 'ordered':
                raw[q] = cache['random'][q]
            else:
                raw[q] = fit_blocks(views, y, t, q)
        cache[tag] = raw
        b = parent[tag]
        missed = masks[tag]['hard'] & ~votes(tag, ids, y, b)[:n].any(1)
        pop = dict(masks[tag], previously_unreached=missed)
        rows = {}
        for name, flag in decisions(raw, b).items():
            row = {s: count(flag[:n], mask, b[:n] != y) for s, mask in pop.items()}
            row['test'] = int(flag[n:].sum())
            rows[name] = row
        report[tag] = rows
        print(tag, [(s, r['all'], r['previously_unreached'], r['test']) for s, r in rows.items()], flush=True)
    dst = ART / 'nov29_class_local_simplex'
    dst.mkdir(exist_ok=True)
    np.savez_compressed(dst/'aligned.npz', ids=ids, y=y, **cache)
    (ROOT/'reports/nov23_matched_learning_curve/class_local_simplex.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
