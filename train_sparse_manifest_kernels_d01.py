"""Fit a group-sparse, multi-kernel classifier on the complete passenger roster."""
import itertools
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_sparse_manifest_kernels'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/train_sparse_manifest_kernels_d01.json'
VIEWS = ('registration', 'spending', 'cabin', 'booking')
PAIRS = tuple(itertools.combinations(range(len(VIEWS)), 2))
BLOCKS = VIEWS + tuple(f'{VIEWS[i]}_{VIEWS[j]}' for i, j in PAIRS)
MODES = ('boost', 'additive', 'equal_kernels', 'sparse_kernels')
TAGS = ('sparse-kernel-19183', 'sparse-kernel-57277', 'contiguous')


def normalized(views, train, rows, rng):
    parts = []
    for view in views:
        center = view[train].mean(0)
        scale = view[train].std(0).clip(.18)
        design = ((view[rows] - center) / scale).clip(-5, 5)
        a, b = rng.integers(0, len(train), size=(2, 768))
        distance = np.linalg.norm(design[a] - design[b], axis=1)
        normalization = np.median(distance[distance > 0])
        parts.append(design / max(float(normalization), .7))
    return parts


def expand(parts, train_size, rng):
    bases = []
    for group in [(i,) for i in range(len(VIEWS))] + list(PAIRS):
        x = np.column_stack([parts[i] for i in group])
        n_features = 128 if len(group) == 1 else 96
        widths = np.repeat((.62, 1.6), n_features // 2)
        omega = rng.normal(size=(x.shape[1], n_features)) / widths
        f = np.cos(x @ omega + rng.uniform(0, 2 * np.pi, n_features)) * np.sqrt(2 / n_features)
        if len(group) == 1:
            f = np.column_stack((.65 * x, f))
        else:
            # Remove fitted main effects from the interaction feature map so
            # it cannot simply substitute for a more weakly shrunk main block.
            main = np.column_stack([np.ones(len(x)), *(bases[i] for i in group)])
            design = main[:train_size]
            correction = np.linalg.solve(design.T @ design + 9 * np.eye(main.shape[1]),
                                         design.T @ f[:train_size])
            f -= main @ correction
        f -= f[:train_size].mean(0)
        norm = np.sqrt(np.square(f[:train_size]).sum(1).mean())
        bases.append(f / max(norm, .12))
    return bases


def fit_classifier(bases, y, train, query, sparsity):
    boundaries = np.r_[1, 1 + np.cumsum([b.shape[1] for b in bases])]
    slices = tuple(slice(a, b) for a, b in zip(boundaries[:-1], boundaries[1:], strict=True))
    x = np.column_stack((np.ones(len(train) + len(query)), *bases))
    xn, xq = x[:len(train)], x[len(train):]
    truth = y[train].astype(float)

    def loss(w):
        logit = xn @ w
        z = w[1:]
        ridge = 4.
        value = np.logaddexp(0, logit).sum() - truth @ logit + .5 * ridge * (z @ z)
        gradient = xn.T @ (expit(logit) - truth)
        gradient[1:] += ridge * z
        for i, region in enumerate(slices):
            v = w[region]
            magnitude = np.sqrt(.035**2 + v @ v)
            shrink = sparsity * (1 if i < 4 else 1.25)
            value += shrink * (magnitude - .035)
            gradient[region] += shrink * v / magnitude
        return value, gradient

    result = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=420, ftol=1e-10, gtol=1e-5))
    if not result.success:
        raise RuntimeError(result.message)
    return xq @ result.x, [float(np.linalg.norm(result.x[region])) for region in slices]


def fit(views, raw, y, train, query, seed):
    rng = np.random.default_rng(seed)
    parts = normalized(views, train, np.r_[train, query], rng)
    bases = expand(parts, len(train), rng)
    native = boost().fit(raw[train], y[train]).predict(raw[query], raw_score=True)
    results = [native]
    norms = []
    for selection, shrink in ((bases[:4], 0.), (bases, 0.), (bases, 12.)):
        score, norm = fit_classifier(selection, y, train, query, shrink)
        results.append(score)
        norms.append(norm)
    return np.column_stack(results), norms


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{v}.csv') for v in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId.to_numpy(str))
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n].to_numpy(bool))
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    reserved = np.isin(group, group[:n][later])
    trainable = known & ~reserved[:n]
    views = matrices(frame)
    raw = np.column_stack(views)
    wrong = y != parent[:n]
    areas = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=later)
    assert (areas['common'] & wrong).sum() == 1281 and (areas['persistent'] & wrong).sum() == 623

    def measure(v):
        return {k: count(v[:n], m, wrong) for k, m in areas.items()} | {'test': int(v[n:].sum())}

    OUT.mkdir(exist_ok=True)
    splits = {}
    voting = []
    for i, tag in enumerate(TAGS):
        fold = group[:n] * 4 // (group.max() + 1) if tag == 'contiguous' else allocation(group[:n], tag, 4)
        scores = np.full((len(ids), len(MODES)), np.nan)
        scales = []
        for j in range(5):
            train = np.flatnonzero(trainable & (fold != j))
            query = np.flatnonzero((fold == j) & ~reserved[:n]) if j < 4 else np.flatnonzero(reserved | (np.arange(len(ids)) >= n))
            assert not np.isin(group[train], group[query]).any()
            assert not reserved[train].any()
            scores[query], learned = fit(views, raw, y, train, query, 65407 + 31 * i + j)
            scales.append(learned)
        assert np.isfinite(scores).all()
        tree, additive, uniform, sparse = ((scores >= 0) != parent[:, None]).T
        flags = dict(tree=tree, additive=additive, uniform=uniform, sparse=sparse,
                     two_interactions=sparse & uniform & ~additive & ~tree,
                     sparse_only=sparse & ~uniform & ~additive & ~tree)
        voting.append(flags)
        native = scores[:n][known]
        target = y[known, None]
        splits[tag] = dict(correct=dict(zip(MODES, ((native >= 0) == target).sum(0).tolist())),
                           log_loss=dict(zip(MODES, (np.logaddexp(0, native) - target * native).mean(0).tolist())),
                           coefficient_norms=scales, actions={k: measure(v) for k, v in flags.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, scores=scores, **flags)
        print(tag, splits[tag]['correct'], splits[tag]['actions']['sparse_only'], flush=True)
    repeated = {k: np.count_nonzero([v[k] for v in voting], axis=0) >= 2 for k in voting[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, blocks=BLOCKS, mode_order=MODES, partitions=splits,
                  repeated={k: measure(v) for k, v in repeated.items()},
                  method='Fit full binary probabilities with four normalized single-view kernel blocks and six '
                         'joint blocks. Project main-view effects out of paired random Fourier maps on the '
                         'same training orders. Compare additive, equal ridge, and additional group-norm '
                         'shrinkage, alongside a full tree. All fitted features and coefficients use other '
                         'bookings only. Late and test predictions use the same early training rows across '
                         'partitions with independently drawn maps. Parent enters only after prediction.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['repeated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
