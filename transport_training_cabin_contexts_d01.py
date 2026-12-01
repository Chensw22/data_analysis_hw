"""Test observed cabin augmentation from closely matched passengers of other bookings."""
import json

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_transport_training_cabin_contexts'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/transport_training_cabin_contexts_d01.json'
TAGS = ('transplant-78283', 'transplant-42979', 'contiguous')
ARMS = ('factual', 'same_region', 'cross_region_same_outcome', 'cross_region_blind')


def match_cabins(views, y, groups, zones, observed, signatures, train, seed):
    """Find three controls with the same recipient support and eligible neighbours."""
    distance_views = [views[j][train] for j in (0, 1, 3)]
    normalized = [
        ((matrix - matrix.mean(0)) / matrix.std(0).clip(.18)).clip(-5., 5.) / np.sqrt(matrix.shape[1])
        for matrix in distance_views
    ]
    representation = np.column_stack(normalized)
    solver = NearestNeighbors(n_neighbors=100, n_jobs=1).fit(representation)
    distances, nearby = solver.kneighbors(representation)
    source = train[nearby]
    broad_match = (
        observed[source] & (groups[source] != groups[train, None]) &
        (signatures[source] == signatures[train, None]) & (distances <= .85)
    )
    same_region = zones[source] == zones[train, None]
    same_label = y[source] == y[train, None]
    candidates = [broad_match & same_region & same_label,
                  broad_match & ~same_region & same_label, broad_match & ~same_region]
    eligible = observed[train] & np.logical_and.reduce([choice.any(1) for choice in candidates])
    recipient = np.flatnonzero(eligible)
    rng = np.random.default_rng(seed)
    selected = []
    for candidate in candidates:
        allowed = candidate[recipient]
        rank = allowed.cumsum(1)
        first_ten = allowed & (rank <= 10)
        # Keep the drawing law constant across matched and outcome-blind arms.
        kernel = np.exp(-distances[recipient] ** 2 / .15) * first_ten
        target = rng.random(len(recipient)) * kernel.sum(1)
        sampled = (kernel.cumsum(1) > target[:, None]).argmax(1)
        assert allowed[np.arange(len(recipient)), sampled].all()
        selected.append(source[recipient, sampled])
    selected = np.column_stack(selected)
    query = train[recipient]
    assert not np.any(groups[query, None] == groups[selected])
    assert np.all(y[query, None] == y[selected[:, :2]])
    metadata = {
        'source_rows': int(len(train)), 'eligible_recipients': int(len(query)),
        'eligible_orders': int(len(np.unique(groups[query]))),
        'blind_donor_disagrees': int((y[query] != y[selected[:, 2]]).sum()),
        'moved_between_regions': int((zones[query] != zones[selected[:, 1]]).sum()),
    }
    return query, selected, metadata


def run():
    ids, y, anchor, known, late, common, persistent, _ = load()
    n = len(y)
    raw = pd.concat([pd.read_csv(ROOT / 'data/raw' / name) for name in ('train.csv', 'test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, raw.PassengerId)
    groups = raw.PassengerId.str.split('_').str[0].astype(int).to_numpy()
    cabin = raw.Cabin.str.split('/', expand=True)
    observed = raw.Cabin.notna().to_numpy()
    zones = (cabin[0] + cabin[2]).fillna('?').to_numpy()
    paid = raw[FEES].gt(0).to_numpy()
    receipt_class = paid[:, [1, 2]].any(1).astype(int) + 2 * paid[:, [0, 3, 4]].any(1)
    signature = pd.Series(raw.HomePlanet.fillna('?').astype(str) + '|' +
                          raw.CryoSleep.astype('string').fillna('?') + '|' +
                          pd.Series(receipt_class).astype('string')).to_numpy()
    early = ~np.isin(groups[:n], np.unique(groups[:n][late]))
    views = matrices(raw)
    x = np.column_stack(views)
    cabin_cols = slice(views[0].shape[1] + views[1].shape[1],
                       views[0].shape[1] + views[1].shape[1] + views[2].shape[1])
    scopes = dict(all=known, common=known & common[:n], persistent=known & persistent[:n],
                  late=known & late, no_purchase=known & (receipt_class[:n] == 0),
                  mixed_receipt=known & (receipt_class[:n] == 3))
    wrong = anchor[:n] != y

    def stats(action):
        return {name: count(action[:n], scope, wrong) for name, scope in scopes.items()} | {
            'test': int(action[n:].sum())}

    results, decisions = {}, []
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        folds = groups * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups, tag, 4)
        raw_scores = np.full((len(ids), len(ARMS)), np.nan)
        matching = []
        for k in np.unique(folds):
            train = np.flatnonzero(early & (folds[:n] != k))
            query = np.flatnonzero(folds == k)
            assert not np.isin(groups[train], groups[query]).any()
            recipients, donors, gaps = match_cabins(views, y, groups, zones, observed, signature, train, 72197 + k)
            matching.append(gaps)
            base_model = boost().fit(x[train], y[train])
            raw_scores[query, 0] = base_model.predict(x[query], raw_score=True)
            labels = np.r_[y[train], y[recipients]]
            weights = np.r_[np.where(np.isin(train, recipients), .7, 1.), np.full(len(recipients), .3)]
            np.testing.assert_allclose(weights.sum(), len(train))
            for j, donor in enumerate(donors.T, start=1):
                synthetic = x[recipients].copy()
                synthetic[:, cabin_cols] = views[2][donor]
                candidate = boost().fit(np.r_[x[train], synthetic], labels, sample_weight=weights)
                raw_scores[query, j] = candidate.predict(x[query], raw_score=True)
        assert np.isfinite(raw_scores).all()
        plain, same, transported, blind = ((raw_scores >= 0) != anchor[:, None]).T
        actions = dict(transported=transported, incremental=transported & ~plain,
                       unique_in_controls=transported & ~plain & ~same & ~blind,
                       both_contexts=transported & same & ~plain)
        decisions.append(actions)
        results[tag] = dict(
            correct=dict(zip(ARMS, ((raw_scores[:n][known] >= 0) == y[known, None]).sum(0).tolist(), strict=True)),
            matching=matching, changes={name: stats(action) for name, action in actions.items()},
        )
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, fold=folds, scores=raw_scores, **actions)
    repeated = {name: np.stack([m[name] for m in decisions]).sum(0) >= 2 for name in decisions[0]}
    results['repeated'] = {name: stats(action) for name, action in repeated.items()}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=anchor, **repeated)
    REPORT.write_text(json.dumps(dict(
        reference=59199611, results=results, method=
        'Select training analogues from distinct other bookings, with recorded cabin and similar route,'
        ' sleep, billing regime, spending and party covariates. Transplant their observed cabin block'
        ' in a fractional training copy while keeping the focal training outcome. Compare same region'
        ' and same label, different region and same label, and different region without label matching.'
        ' Originals and copies retain total unit weight. No query or reserved late label enters'
        ' model fitting or donor selection. Held-out rows are scored with their factual cabins.'
    ), indent=2) + '\n')
    for tag in TAGS:
        print(tag, results[tag]['correct'], results[tag]['changes']['unique_in_controls'], flush=True)
    print(results['repeated'])


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
