"""Test count-direction corroboration with matched, independent booking profiles."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_match_disputed_booking_totals'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/match_disputed_booking_totals_d01.json'
TAGS = ('count-reference-56381', 'count-reference-16229', 'contiguous')
REPLICATION = ('count-replication-43261', 'count-replication-89137')
RULES = ('raw', 'candidate', 'direction', 'both', 'strict', 'neighbor_width_confirmed')


def evidence_scores(views, y, groups, t, q, bank):
    fitted = np.full((len(groups), len(views)), np.nan)
    held_predictions = []
    for j in range(3):
        fit = t[bank[t] != j]
        cal = t[bank[t] == j]
        assert not np.isin(groups[fit], groups[cal]).any()
        ask = np.r_[cal, q]
        current = np.column_stack([
            boost().fit(x[fit], y[fit]).predict_proba(x[ask])[:, 1] for x in views
        ])
        fitted[cal] = current[:len(cal)]
        held_predictions.append(current[len(cal):])
    fitted[q] = np.mean(held_predictions, axis=0)
    assert np.isfinite(fitted[np.r_[t, q]]).all()
    return fitted


def make_episodes(orders, parent, p, conf, bills, age, asleep):
    rows, direction, owner, structure, representation = [], [], [], [], []
    for k, order in enumerate(orders):
        signed_delta = p[order] - parent[order, None]
        aggregate = signed_delta.sum(0)
        alternative = (p[order] >= .5).sum(0) - parent[order].sum()
        spending = bills[order]
        paid = spending > 0
        total = spending.sum(1)
        mixed = paid[:, [1, 2]].any(1) & paid[:, [0, 3, 4]].any(1)
        common = np.r_[len(order), parent[order].mean(), aggregate, alternative,
                       p[order].var(0), conf[order].mean(), asleep[order].mean(),
                       mixed.mean(), np.log1p(total).mean(), np.log1p(total).std(),
                       paid.mean(0)]
        for step in (-1, 1):
            eligible = np.flatnonzero(parent[order] != (step == 1))
            if not len(eligible):
                continue
            # Pick the strongest person already nominated by any two of the
            # three independently trained field views.
            support = np.median(step * (p[order][eligible] - .5), axis=1)
            j = eligible[np.argmax(support)]
            if support.max() <= 0:
                continue
            focal = order[j]
            rows.append(focal)
            direction.append(step)
            owner.append(k)
            structure.append([len(order), parent[order].sum()])
            peer_evidence = aggregate - signed_delta[j]
            representation.append(np.r_[common, p[focal], conf[focal], peer_evidence,
                                         age[focal] / 45, asleep[focal], mixed[j],
                                         np.log1p(total[j]), np.log1p(spending[j])])
    return (np.array(rows), np.array(direction), np.array(owner),
            np.array(structure), np.array(representation))


def neighbours(x, structure, steps, t, q, targets):
    center = x[t].mean(0)
    scale = x[t].std(0).clip(.12)
    design = ((x-center)/scale).clip(-5, 5)
    rates = np.zeros((len(q), 2, targets.shape[1]))
    for start in range(0, len(q), 160):
        ask = q[start:start+160]
        distance = cdist(design[ask], design[t], 'sqeuclidean') / design.shape[1]
        # Strongly prioritize the same baseline count and the same uncertainty
        # direction. An opposing direction never supplies a donor.
        differences = abs(structure[ask, None] - structure[t])
        distance += .5 * differences[:, :, 0] + .7 * differences[:, :, 1]
        distance[steps[ask, None] != steps[t]] = np.inf
        closest = np.argsort(distance, axis=1, kind='stable')[:, :64]
        for j, width in enumerate((24, 64)):
            selected = closest[:, :width]
            d = np.take_along_axis(distance, selected, axis=1)
            assert np.isfinite(d).all()
            weight = np.exp(-2 * (d-d[:, :1]) / (d[:, -1:] + .8))
            result = (weight[:, :, None] * targets[t[selected]]).sum(1)
            # A symmetric prior shrinks the conditional estimate toward no action.
            rates[start:start+len(ask), j] = (result+2)/(weight.sum(1)[:, None]+4)
    return rates


def fit_fold(views, y, base, known, early, group, bookings, fee, age, asleep, conf, partition, k, bank):
    n = len(y)
    t = np.flatnonzero(early & (partition[:n] != k))
    q = np.flatnonzero(partition == k)
    assert not np.isin(group[t], group[q]).any()
    p = evidence_scores(views, y, group, t, q, bank)

    # Training targets are only available where the entire booking was observed.
    # Query episodes may include incomplete local orders and the full test roster.
    train_groups = set(group[t])
    query_groups = set(group[q])
    orders = [rows for rows in bookings if np.isfinite(p[rows]).all() and
              (partition[rows[0]] == k or (rows[-1] < n and known[rows].all()))]
    rows, steps, owners, shape, raw = make_episodes(orders, base, p, conf, fee, age, asleep)
    train = np.flatnonzero(np.isin(group[rows], list(train_groups)))
    query = np.flatnonzero(np.isin(group[rows], list(query_groups)))
    is_wrong = y[rows[train]] != base[rows[train]]
    count_delta = np.asarray([int(y[orders[i]].sum()) - int(base[orders[i]].sum())
                              for i in owners[train]])
    supports_step = count_delta*steps[train] > 0
    targets = np.zeros((len(rows), 3))
    targets[train] = np.c_[is_wrong, supports_step, is_wrong & supports_step]
    estimates = neighbours(raw, shape, steps, train, query, targets)

    ballots = {name: np.zeros(len(group), bool) for name in RULES}
    single = estimates[:, 0]
    wide = estimates[:, 1]
    count_raw = np.asarray([np.median((p[orders[i]] >= .5).sum(0) - base[orders[i]].sum())
                            for i in owners[query]])
    raw_direction = count_raw * steps[query] > 0
    policy = (raw_direction, single[:, 0] > .5, single[:, 1] > .5,
              (single[:, 0] > .5) & (single[:, 1] > .5),
              single[:, 2] > .5,
              (single[:, 0] > .5) & (single[:, 1] > .5) & (wide[:, 0] > .5) & (wide[:, 1] > .5))
    for label, active in zip(RULES, policy, strict=True):
        candidates = np.flatnonzero(active)
        # When an order has both a plus and a minus action, keep the one with
        # the highest optional count-and-member probability.
        rank = candidates[np.argsort(-single[candidates, 2], kind='stable')]
        _, first = np.unique(owners[query[rank]], return_index=True)
        chosen = query[rank[first]]
        ballots[label][rows[chosen]] = True
        assert np.unique(group[rows[chosen]]).size == len(chosen)

    enough = np.asarray([order[-1] < n and known[order].all() for order in orders])
    judged = enough[owners[query]]
    d = query[judged]
    true_move = np.asarray([int(y[orders[i]].sum()) - int(base[orders[i]].sum())
                            for i in owners[d]]) * steps[d] > 0
    brier = ((single[judged, 1] - true_move) ** 2).mean()
    return ballots, {'local_direction_examples': len(d), 'direction_brier': float(brier),
                     'eligible_test_people': int((rows[query] >= n).sum())}


def run():
    ids, y, base, known, late, common, persistent, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    late_groups = np.unique(groups[:n][late])
    early = ~np.isin(groups[:n], late_groups)
    bookings = [v for v in frame.groupby(groups).indices.values() if len(v) > 1]
    blocks = matrices(frame)
    # All models use the same orders. Their feature views, not test outcomes,
    # determine which count disagreement supports a possible correction.
    views = [np.column_stack(blocks), np.column_stack([blocks[0], blocks[1]]),
             np.column_stack([blocks[1], blocks[2], blocks[3]])]
    bills = frame[FEES].fillna(0).to_numpy()
    asleep = frame.CryoSleep.eq(True).to_numpy()
    age = frame.Age.fillna(28).to_numpy()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids, archive['ids'])
        conf = archive['conf']
    old_error = y != base[:n]
    scopes = dict(all=known, common=known&common[:n], persistent=known&persistent[:n], late=late)
    def tally(v):
        return {name:count(v[:n], scope, old_error) for name,scope in scopes.items()} | {'test':int(v[n:].sum())}
    OUT.mkdir(exist_ok=True)
    masks = []
    result = {}
    for tag in TAGS + REPLICATION:
        part = groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups, tag, 4)
        bank = allocation(groups, tag+'-pilot', 3)
        held = {name:np.zeros(len(ids),bool) for name in RULES}
        metrics = []
        for k in range(4):
            flags, diagnostic = fit_fold(views, y, base, known, early, groups, bookings,
                                         bills, age, asleep, conf, part, k, bank)
            for name, v in flags.items():
                held[name] |= v
            metrics.append(diagnostic)
        result[tag] = dict(actions={name:tally(v) for name,v in held.items()}, diagnostics=metrics)
        masks.append(held)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=part,**held)
    for label, parts, minimum in [('repeated', masks[:3], 2), ('five_partitions', masks, 3)]:
        majority = {name:np.stack([m[name] for m in parts]).sum(0)>=minimum for name in RULES}
        for v in majority.values():
            assert np.unique(groups[v]).size == int(v.sum())
        result[label] = {name:tally(v) for name,v in majority.items()}
    REPORT.write_text(json.dumps(dict(reference=59199611,results=result,method=
        'Within each four-way booking split, three feature-view models independently produce held orders and '
        'cross-fitted donor scores. Select at most one candidate per direction when two models oppose the '
        'release, then match 24 or 64 independent earlier booking profiles with similar implied count, '
        'financial fields and predicted count changes. Compare candidate correctness to the actual direction '
        'of the count error, and use at most one change per booking. Later reserved orders do not train '
        'base or matching models. The incumbent and archived confidence were previously selected on local labels. '
        'Two new partition seeds check the same rules and a three-of-five consensus.'),
        indent=2)+'\n')
    print(result['repeated'],flush=True)
    print(result['five_partitions'],flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
