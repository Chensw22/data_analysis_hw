"""Estimate local transport effects from distinct labeled bookings under physical holdout."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, eye, hstack, kron
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from rebuild_reserved_order_models_d02 import OUT as CLEAN
from route_archived_corrections_on_later_bookings_d02 import OUT as HISTORY
from scored_missing_receipts_d01 import load

OUT = ART / 'dec02_transfer_berth_fields'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/transfer_berth_fields_across_passenger_groups_d02.json'
TAGS = ('reserved-raw-80971', 'booking_contiguous', 'berth_contiguous')
MODES = ('clean_reference', 'booking_sequence', 'own_cohort', 'shifted_shared_field', 'actual_shared_field')
KNOTS = 24


def interpolation(position, kinds):
    use = np.flatnonzero(np.isfinite(position))
    idx = position[use] * (KNOTS - 1)
    lo = np.minimum(idx.astype(int), KNOTS - 2)
    edge = idx - lo
    offset = KNOTS * kinds[use] + lo
    return csr_matrix((np.r_[1 - edge, edge], (np.tile(use, 2), np.r_[offset, offset + 1])),
                      shape=(len(position), (int(kinds.max()) + 1) * KNOTS))


def smoothing(block, magnitude):
    size = block.shape[1]
    cycles = size // KNOTS
    stiffness = np.diff(np.eye(KNOTS), n=2, axis=0)
    curvature = csr_matrix(stiffness.T @ stiffness)
    return magnitude * eye(size, format='csr') + 10. * kron(eye(cycles), curvature, format='csr')


def field_fit(design, penalty, train, labels, training_offset, ask):
    x = design[train]

    def objective(coefficients):
        z = training_offset + x @ coefficients
        p = penalty @ coefficients
        loss = (np.logaddexp(0, z) - labels * z).sum() + .5 * coefficients @ p
        return loss, x.T @ (expit(z) - labels) + p

    result = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B',
                      options=dict(maxiter=330, ftol=1.e-9, gtol=1.e-6))
    if not result.success:
        raise RuntimeError(result.message)
    return design[ask] @ result.x


def calibration(x, labels, change, query, change_query):
    design = np.column_stack((np.ones(len(x)), x, change))
    weights = np.array([1., 8., 12.])

    def objective(coefficients):
        z = x + design @ coefficients
        penalty = weights * coefficients
        return (np.logaddexp(0, z) - labels * z).sum() + .5 * coefficients @ penalty, design.T @ (expit(z) - labels) + penalty

    fit = minimize(objective, np.zeros(design.shape[1]), jac=True, method='L-BFGS-B', options=dict(maxiter=180))
    if not fit.success:
        raise RuntimeError(fit.message)
    design_query = np.column_stack((np.ones(len(query)), query, change_query))
    return expit(query + design_query @ fit.x)


def locations(frame, group):
    fields = frame.Cabin.str.split('/', expand=True)
    deck = fields[0].fillna('?').to_numpy(str)
    side = fields[2].fillna('?').to_numpy(str)
    lane = np.char.add(deck, side)
    berth = pd.to_numeric(fields[1])
    # Rank within occupied positions, so missing berth numbers do not create artificial gaps.
    phase = berth.groupby(lane).rank(method='dense')
    pos = ((phase - .5) / phase.groupby(lane).transform('max')).to_numpy()
    fees = frame[FEES].gt(0).to_numpy()
    retail = fees[:, [1, 2]].any(1)
    personal = fees[:, [0, 3, 4]].any(1)
    asleep = frame.CryoSleep.eq(True).to_numpy()
    sleep = asleep & ~(retail | personal)
    mixed = frame.CryoSleep.eq(False).to_numpy() & retail & personal
    solo = np.bincount(group)[group] == 1
    profile = np.select((sleep, mixed, ~(retail | personal)), (0, 1, 2), 3)
    lane_code = pd.factorize(lane)[0]
    kinds = pd.factorize(4 * lane_code + profile)[0]
    booking = (group - group.min()) / (group.max() - group.min())
    # Keep the placebo's label support in the same physical quarter under block holdout.
    quarter = np.minimum(3, (np.nan_to_num(pos) * 4).astype(int))
    cells = ((kinds * 4 + np.minimum(3, (booking * 4).astype(int))) * 4 + quarter) * 2 + solo
    shifted = pos.copy()
    rng = np.random.default_rng(12619)
    for cell in np.unique(cells):
        keep = rng.permutation(np.flatnonzero((cells == cell) & np.isfinite(pos)))
        if not len(keep):
            continue
        keep = keep[np.argsort(group[keep], kind='stable')]
        step = int(np.unique(group[keep], return_counts=True)[1].max())
        if 2 * step <= len(keep):
            donor = np.roll(keep, step)
            assert (group[donor] != group[keep]).all()
            shifted[keep] = pos[donor]
    actual = interpolation(pos, lane_code)
    place = interpolation(shifted, lane_code)
    specific = interpolation(pos, kinds)
    registration_order = interpolation(booking, lane_code)
    designs = (registration_order, specific, hstack((specific, place), format='csr'),
               hstack((specific, actual), format='csr'))
    penalties = [smoothing(design, 5.) for design in designs]
    g = (deck == 'G') & sleep
    f = (deck == 'F') & mixed
    return designs, penalties, pos, g, f, int(np.count_nonzero(np.isfinite(pos) & (pos != shifted)))


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{part}.csv', usecols=lambda field: field != 'Name')
                       for part in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    np.testing.assert_array_equal(y, frame.Transported.iloc[:n])
    with np.load(CLEAN / 'design.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        np.testing.assert_array_equal(z['y'], y)
        group, reserve, folds = [z[k] for k in ('group', 'reserved', 'folds')]
    assert reserve[n:].all() and reserve[np.flatnonzero(later)].all()
    fields = frame.drop(columns='Transported')
    reg, bills, cabin, party = matrices(fields)
    # Keep the participant's raw berth covariates in every reference prediction.
    raw = np.column_stack((reg, bills, cabin, party))
    designs, penalties, pos, g_sleep, f_mixed, placebo_moves = locations(fields, group)
    berth_quarter = np.where(np.isfinite(pos), np.minimum(3, (np.nan_to_num(pos) * 4).astype(int)), -1)
    OUT.mkdir(exist_ok=True)
    with np.load(HISTORY / 'actions.npz') as z:
        for key, expected in [('ids', ids), ('y', y), ('parent', parent)]:
            np.testing.assert_array_equal(z[key], expected)
        uncovered = ~z['full'].any(1)
    wrong = y != parent[:n]
    scopes = dict(all=known, later=later, common=known & common[:n], persistent=known & persistent[:n],
                  uncovered=known & persistent[:n] & uncovered[:n],
                  uncovered_g=known & persistent[:n] & uncovered[:n] & g_sleep[:n] & parent[:n],
                  uncovered_f=known & persistent[:n] & uncovered[:n] & f_mixed[:n] & ~parent[:n])
    assert (scopes['uncovered'] & wrong).sum() == 482

    def evaluate(changes):
        return {name: count(changes[:n], scope, wrong) for name, scope in scopes.items()} | {'test': int(changes[n:].sum())}

    result, all_moves = {}, []
    for tag, fold in zip(TAGS, folds, strict=True):
        probabilities = np.full((len(ids), len(MODES)), np.nan)
        rotation = allocation(group, tag + '-field-18257', 4)
        fitting = []
        for k in range(5):
            train = np.flatnonzero(~reserve[:n] & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            available = len(train)
            if tag == 'berth_contiguous' and k < 4:
                blocked = group[berth_quarter == k]
                train = train[~np.isin(group[train], blocked)]
                assert not np.isin(group[train], blocked).any()
            assert not reserve[train].any() and not np.isin(group[train], group[query]).any()
            fitted_rotations = []
            for j in range(4):
                contexts = rotation[train]
                build = train[(contexts != j) & (contexts != (j + 1) % 4)]
                donors = train[contexts == j]
                calibrate = train[contexts == (j + 1) % 4]
                assert len(build) + len(donors) + len(calibrate) == len(train)
                assert sum(len(np.unique(group[rows])) for rows in (build, donors, calibrate, query)) == len(np.unique(group[np.r_[train, query]]))
                asked = np.r_[calibrate, query]
                model = boost().fit(raw[build], y[build])
                z = logit(model.predict_proba(raw[np.r_[donors, asked]])[:, 1].clip(.001, .999))
                d = z[:len(donors)]
                a = z[len(donors):]
                s = len(calibrate)
                empty = np.zeros(len(asked))
                terms = [empty] + [field_fit(design, penalty, donors, y[donors], d, asked)
                                   for design, penalty in zip(designs, penalties, strict=True)]
                fitted_rotations.append(np.column_stack([calibration(a[:s], y[calibrate], value[:s], a[s:], value[s:])
                                                        for value in terms]))
                fitting.append(dict(fold=k, rotation=j, baseline=len(build), donor=len(donors), calibration=len(calibrate),
                                    query=len(query), guard_band_removed=available - len(train)))
            probabilities[query] = np.mean(fitted_rotations, axis=0)
            print(tag, k, len(train), available - len(train), flush=True)
        assert np.isfinite(probabilities).all()
        moves = (probabilities >= .5) != parent[:, None]
        channels = dict(zip(MODES, moves.T, strict=True))
        channels['shared_only'] = moves[:, -1] & ~moves[:, :-1].any(1)
        all_moves.append(channels)
        correct = (probabilities[:n] >= .5) == y[:, None]
        # Keep the physical-block accuracy for rows actually in their order's assigned berth quarter.
        physical = known & (fold[:n] < 4) & (fold[:n] == berth_quarter[:n])
        result[tag] = dict(correct=dict(zip(MODES, correct[known].sum(0).tolist(), strict=True)),
                           later_correct=dict(zip(MODES, correct[later].sum(0).tolist(), strict=True)),
                           quartile_aligned_correct=dict(zip(MODES, correct[physical].sum(0).tolist(), strict=True)),
                           quartile_aligned_rows=int(physical.sum()),
                           actions={name: evaluate(flag) for name, flag in channels.items()}, fitting=fitting)
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, probabilities=probabilities, fold=fold, **channels)
        print(tag, result[tag]['correct'], result[tag]['actions']['shared_only']['uncovered'], flush=True)
    repeated = {name: np.count_nonzero([bank[name] for bank in all_moves], axis=0) >= 2 for name in all_moves[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, verified_rows=int(known.sum()), placebo_rows=placebo_moves,
                  scope_errors={name: int((scope & wrong).sum()) for name, scope in scopes.items()},
                  partitions=result, repeated={name: evaluate(flag) for name, flag in repeated.items()},
                  method='Use four disjoint sets of bookings inside each outer fit: two parts for a raw outcome model, '
                         'one for learning additive residual fields and one for calibrating transfer. Estimate smoothed '
                         'Bernoulli log odds at equally spaced rank knots within cabin lanes. Compare booking sequence, '
                         'own-cohort fields, shared fields pooled across spending and sleep regimes, and a matched '
                         'permutation of the shared positions. All arms retain raw berth features in their base learner. '
                         'Each physical holdout also removes every training booking having any recorded person in the '
                         'held berth quarter. Reserve all later bookings and test from every fit stage. Use the frozen '
                         'incumbent and historical cohort only when measuring corrections and harms.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print('repeated', report['repeated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
