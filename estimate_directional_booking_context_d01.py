"""Test directional changes in nearby unlabelled booking composition on two roster axes."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_estimate_directional_booking_context'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/estimate_directional_booking_context_d01.json'
TAGS = ('directional-context-53899', 'directional-context-97213', 'contiguous')
WINDOWS = (3, 12, 36)
ARMS = ('plain', 'symmetric_context', 'locally_shuffled_direction', 'actual_direction')


def stratum_features(frame, groups):
    room = frame.Cabin.str.split('/', expand=True)
    fee = frame[FEES].to_numpy(float)
    observed = fee > 0
    retail = observed[:, [1, 2]].any(1)
    personal = observed[:, [0, 3, 4]].any(1)
    records = pd.DataFrame(dict(booking=groups, lane=(room[0] + room[2]).fillna('?'),
                                cabin_number=pd.to_numeric(room[1]),
                                is_earth=frame.HomePlanet.eq('Earth'),
                                is_europa=frame.HomePlanet.eq('Europa'),
                                asleep=frame.CryoSleep.eq(True),
                                child=frame.Age.lt(13),
                                age=frame.Age.fillna(28) / 40,
                                size=np.log1p(pd.Series(groups).map(pd.Series(groups).value_counts())),
                                zero=~(retail | personal), mixed=retail & personal,
                                retail=retail, personal=personal,
                                amount=np.log1p(np.nansum(fee, axis=1)) / 8,
                                missing=np.isnan(fee).sum(1) / fee.shape[1]))
    means = records.groupby(['lane', 'booking'], as_index=False).mean(numeric_only=True)
    coordinates = ['lane', 'booking', 'cabin_number']
    return records[coordinates], means, [c for c in means if c not in coordinates]


def windows(profile, mapping):
    size = len(profile)
    row = np.arange(size)[:, None]
    directions = []
    symmetric = []
    for width in WINDOWS:
        half = []
        mass = []
        for side in (-1, 1):
            rank = row + side * np.arange(1, width + 1)
            donor = mapping[rank.clip(0, size - 1)]
            valid = (rank >= 0) & (rank < size) & (donor != row)
            n = valid.sum(1)
            value = np.einsum('ij,ijk->ik', valid, profile[donor])
            half.append(value)
            mass.append(n[:, None])
        left, right = half
        nl, nr = mass
        average = (left + right) / (nl + nr).clip(1)
        # Shrink directional comparisons at track edges, where one half has fewer observations.
        support = np.minimum(nl, nr) / (2 + np.minimum(nl, nr))
        gradient = support * (right / nr.clip(1) - left / nl.clip(1))
        symmetric.append(average)
        directions.append(gradient)
    return np.column_stack(symmetric), np.column_stack(directions)


def representation(frame, groups):
    records, lanes, fields = stratum_features(frame, groups)
    address = pd.MultiIndex.from_frame(records[['lane', 'booking']])
    rng = np.random.default_rng(94789)
    blocks = []
    for coordinate in ('booking', 'cabin_number'):
        current = []
        for _, track in lanes.groupby('lane', sort=True):
            if coordinate == 'cabin_number' and track[coordinate].isna().all():
                continue
            track = track.sort_values(list(dict.fromkeys((coordinate, 'booking'))), kind='stable')
            marks = track[fields].to_numpy(float)
            marks = (marks - marks.mean(0)) / marks.std(0).clip(.12)
            natural = np.arange(len(track))
            shuffled = natural.copy()
            # Shuffle nearby ranks only, preserving lane and its broad evolution.
            for start in range(0, len(track), 64):
                stop = min(start + 64, len(track))
                shuffled[start:stop] = rng.permutation(natural[start:stop])
            symmetric, actual = windows(marks, natural)
            _, sham = windows(marks, shuffled)
            table = pd.DataFrame(np.column_stack((symmetric, actual, sham)),
                                 index=pd.MultiIndex.from_frame(track[['lane', 'booking']]))
            current.append(table)
        aligned = pd.concat(current).reindex(address).to_numpy()
        blocks.append(np.split(aligned, 3, axis=1))
    pooled, real, shuffled = (np.column_stack([b[i] for b in blocks]) for i in range(3))
    return pooled, real, shuffled


def run():
    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{v}.csv', usecols=lambda c: c != 'Name')
                       for v in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    np.testing.assert_array_equal(frame.Transported.iloc[:n], y)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(groups[:n], groups[:n][late])
    numeric = np.column_stack((*matrices(frame), groups / groups.max()))
    context, directional, placebo = representation(frame, groups)
    pooled = np.column_stack((numeric, context))
    designs = (numeric, pooled, np.column_stack((pooled, placebo)), np.column_stack((pooled, directional)))
    wrong = y != parent[:n]
    areas = dict(all=known, common=known & common[:n], persistent=known & persistent[:n], later=late)

    def assess(flag):
        return {k: count(flag[:n], m, wrong) for k, m in areas.items()} | {'test': int(flag[n:].sum())}

    OUT.mkdir(exist_ok=True)
    results, decisions = {}, []
    for tag in TAGS:
        assignment = groups[:n] * 4 // (groups.max() + 1) if tag == 'contiguous' else allocation(groups[:n], tag, 4)
        scores = np.full((len(ids), len(ARMS)), np.nan)
        for k in range(5):
            t = np.flatnonzero(early & (assignment != k))
            q = np.flatnonzero(assignment == k) if k < 4 else np.arange(n, len(ids))
            assert not np.isin(groups[t], groups[q]).any()
            for j, design in enumerate(designs):
                scores[q, j] = boost().fit(design[t], y[t]).predict(design[q], raw_score=True)
        assert np.isfinite(scores).all()
        original, symmetric, fake, real = ((scores >= 0) != parent[:, None]).T
        flags = dict(real=real, real_only=real & ~(original | symmetric | fake),
                     symmetric_only=symmetric & ~original, context_agreement=real & symmetric & ~original)
        results[tag] = dict(correct=dict(zip(ARMS, ((scores[:n][known] >= 0) == y[known, None]).sum(0).tolist())),
                            actions={k: assess(v) for k, v in flags.items()})
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, y=y, parent=parent, scores=scores, **flags)
        decisions.append(flags)
        print(tag, results[tag]['correct'], results[tag]['actions']['real_only'], flush=True)
    repeated = {k: np.count_nonzero([p[k] for p in decisions], axis=0) >= 2 for k in decisions[0]}
    np.savez_compressed(OUT / 'actions.npz', ids=ids, y=y, parent=parent, **repeated)
    report = dict(reference=59199611, arms=ARMS, splits=results, repeated={k: assess(v) for k, v in repeated.items()},
                  method='Treat one booking as one mark in each cabin lane. Compute booking-composition '
                         'averages and forward-minus-backward contrasts at three scales along booking rank '
                         'and physical cabin rank. Exclude the focal booking from all neighborhoods. '
                         'Controls include only symmetric averages or shuffle direction locally within the '
                         'lane, retaining broad composition. The unlabelled train and test manifests define '
                         'the neighborhoods. All label fitting excludes the reserved later bookings and the query booking.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    print(report['repeated'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
