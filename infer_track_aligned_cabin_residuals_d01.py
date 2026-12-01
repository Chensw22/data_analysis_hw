"""Learn when residuals on nearby cabin tracks transfer between whole bookings."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from map_new_models_across_all_shared_misses_d01 import OUT as AREA
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

OUT = ART / 'dec01_infer_track_aligned_cabin_residuals'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/infer_track_aligned_cabin_residuals_d01.json'
TAGS = ('cabin-warp-75029', 'cabin-warp-94307', 'contiguous')
METHODS = ('personal', 'within_track', 'track_and_aligned', 'track_and_unwarped', 'track_and_shifted')


def berth_geometry(frame, groups):
    cabin = frame.Cabin.str.split('/', expand=True)
    lane = (cabin[0] + cabin[2]).fillna('?').to_numpy()
    room = pd.to_numeric(cabin[1]).to_numpy()
    booking = groups / groups.max()
    rank = np.full(len(room), np.nan)
    clock = rank.copy()
    for name in np.unique(lane[lane != '?']):
        rows = np.flatnonzero(lane == name)
        track = pd.Series(booking[rows]).groupby(room[rows]).median()
        rank[rows] = (np.searchsorted(track.index, room[rows]) + .5) / len(track)
        # Smooth the lookup from cabin-tower coordinate to booking order using
        # one record per physical cabin. Use only the unlabeled roster.
        local_clock = track.rolling(17, center=True, min_periods=1).median()
        clock[rows] = np.interp(room[rows], track.index, local_clock)
    return lane, rank, clock


def residual_features(x, groups, lane, rank, clock, paid, bank, ask, residual):
    assert not np.isin(groups[bank], groups[ask]).any()
    valid = bank[lane[bank] != '?']
    multiplicity = pd.Series(groups[valid]).map(pd.Series(groups[valid]).value_counts()).to_numpy()
    output = np.zeros((len(ask), 4, 5))
    for start in range(0, len(ask), 240):
        block = slice(start, start + 240)
        q = ask[block]
        distance = cdist(x[q], x[valid], 'sqeuclidean')
        similar = np.exp(-distance / 2)
        within = lane[q, None] == lane[valid]
        eligible = lane[q, None] != '?'
        pairs = [
            (rank[q], rank[valid], within),
            (clock[q], clock[valid], ~within),
            (rank[q], rank[valid], ~within),
            (clock[q], (clock[valid] + .37) % 1, ~within),
        ]
        for j, (center, donor, subset) in enumerate(pairs):
            difference = np.nan_to_num(abs(center[:, None] - donor), nan=10.)
            weight = np.exp(-difference / .024) * subset * eligible / multiplicity
            matched = weight * similar
            same_payment = paid[q, None] == paid[valid]
            for k, w in enumerate((weight, matched, matched * same_payment, matched * ~same_payment)):
                output[block, j, k] = (w @ residual[valid]) / (6 + w.sum(1))
            output[block, j, 4] = np.log1p(matched.sum(1))
    return output


def fit_fold(views, groups, location, paid, y, train, query, split):
    assert not np.isin(groups[train], groups[query]).any()
    label_free = np.column_stack([((v - v[train].mean(0)) / v[train].std(0).clip(.15)).clip(-5,5)
                                 / np.sqrt(v.shape[1]) for v in views[:2]])
    field = np.column_stack(views)
    outer_probability = np.zeros(len(groups))
    residual = np.zeros(len(groups))
    donor_models = []
    for j in range(3):
        learn = train[split[train] != j]
        probe = train[split[train] == j]
        pilot = boost().fit(field[learn], y[learn])
        residual[probe] = y[probe] - pilot.predict_proba(field[probe])[:, 1]
        donor_models.append(pilot.predict_proba(field[query])[:, 1])
        outer_probability[probe] = y[probe] - residual[probe]
    outer_probability[query] = np.mean(donor_models, axis=0)
    spatial = np.zeros((len(groups), 4, 5))
    for j in range(3):
        bank = train[split[train] != j]
        ask = np.r_[train[split[train] == j], query[split[query] == j]]
        spatial[ask] = residual_features(label_free, groups, *location, paid, bank, ask, residual)
    return outer_probability, spatial


def run():
    ids, y, parent, known, later, six, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / filename) for filename in ('train.csv', 'test.csv')],
                      ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    mixed = frame[FEES[1:3]].gt(0).any(axis=1).to_numpy() & frame[[FEES[0], *FEES[3:]]].gt(0).any(axis=1).to_numpy()
    fields = matrices(frame)
    berth = berth_geometry(frame, groups)
    views = fields[:2] + [np.delete(fields[2], range(fields[2].shape[1] - 6, fields[2].shape[1] - 2), axis=1), fields[3]]
    with np.load(AREA / 'aligned.npz') as d:
        np.testing.assert_array_equal(ids, d['ids'])
        np.testing.assert_array_equal(parent, d['parent'])
        area = d['previous'] & d['unchallenged']
    with np.load(ART / 'nov30_tabicl_pair_evidence/reference.npz') as d:
        np.testing.assert_array_equal(ids, d['ids'])
        conf = d['conf']
    old_error = y != parent[:n]
    learnable = ~np.isin(groups[:n], np.unique(groups[:n][later]))
    def stats(flag):
        masks = dict(all=known, shared=known&six[:n], persistent=known&area[:n],
                     no_positive=known&~paid[:n], mixed=known&mixed[:n], reserved_late=later)
        return {key:count(flag[:n], mask, old_error) for key,mask in masks.items()} | {'test':int(flag[n:].sum())}
    results = {}
    all_rules = []
    OUT.mkdir(exist_ok=True)
    sign = np.where(parent, -1., 1.)
    for tag in TAGS:
        fold = groups * 4 // (groups.max()+1) if tag == 'contiguous' else allocation(groups, tag, 4)
        inner = allocation(groups, tag+'residual-bank', 3)
        scores = np.full((len(ids), len(METHODS)), np.nan)
        for k in range(4):
            train = np.flatnonzero(learnable & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            prob, spatial = fit_fold(views, groups, berth, paid, y, train, query, inner)
            common = np.c_[conf, parent, paid, mixed, sign * (2 * prob - 1)]
            signed = spatial * sign[:,None,None]
            local = np.c_[common, signed[:,0]]
            for j, design in enumerate((common, local, *(np.c_[local, signed[:,s]] for s in (1,2,3)))):
                scores[query,j] = fit_offset(design, -conf, old_error, train, query)
        assert np.isfinite(scores).all()
        plain, local, aligned, ranks, shuffled = (scores > 0).T
        rules = dict(aligned=aligned, within_track=local, new_aligned=aligned & ~plain & ~local,
                     beyond_controls=aligned & ~plain & ~local & ~ranks & ~shuffled)
        all_rules.append(rules)
        results[tag] = dict(actions={key:stats(flag) for key,flag in rules.items()},
                            brier=(np.square(expit(scores[:n][known])-old_error[known,None]).mean(0)).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,fold=fold,**rules)
        print(tag, results[tag]['actions']['new_aligned'],flush=True)
    results['repeated'] = {key:stats(np.stack([r[key] for r in all_rules]).sum(0)>=2) for key in all_rules[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640, methods=METHODS, results=results, method=
        'Train a nonnumeric-berth outcome model and cross-fit residuals inside each outer training set. '
        'Construct donor features from other bookings, downweighting distant coordinates and differing bills '
        'or registration. Compare own track, other tracks synchronized to booking order, raw cabin rank and '
        'circularly shifted synchronization. All late orders are absent from model and readout fitting. '
        'Archived incumbent confidence and decisions are used as a frozen offset and error target.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
