"""Complete the four-release silent-region replay on both classes and every receipt type."""
import json
from time import monotonic

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import refit_mixed_receipt_dissent_panel_n30 as mixed_panel
import refit_zero_receipt_dissent_panel_n30 as panel
from age_hazard_evidence_n29 import ART, FEES, ROOT
from audit_shared_failure_directions_n29 import test_consensus
from four_tied_releases_n30 import data
from intersect_manifest_triggers_n30 import prior_votes
from joint_split_search_n30 import OUT as SEARCH
from locate_unrecovered_passengers_n30 import inventory
from map_broad_rescue_overlap_n30 import opinion_panels, restore

OUT = ART / 'nov30_complete_dissent_panel'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/refit_complete_dissent_panel_n30.json'


def models(f, solo):
    views = panel.matrices(f)
    reg, bill, berth, party = views
    lane, pos = panel.spatial.geometry(f)
    spatial = np.c_[reg, bill, pd.get_dummies(pd.Series(lane), dtype=float), party]
    geo = spatial, np.c_[spatial, berth], lane, pos, panel.receipt_design(f)[2]
    age = panel.age.design(f)[:5]
    age_bands, stage = panel.stage_features(f, solo)
    manifest = panel.manifest.design(f)
    receipt = np.c_[reg, berth, party], np.log1p(f[FEES].to_numpy())
    paid_models = mixed_panel.cross.design(f), mixed_panel.exchange.design(f)
    return views, geo, age, age_bands, stage, manifest, receipt, paid_models


def predict(features, g, y, t, q, paid, hp, parent, conf, age, cabin):
    views, (sx, ss, lane, pos, dom), af, ab, sf, mf, rf, ep = features
    sign = np.where(parent[q], -1., 1.)[:, None]
    common = np.column_stack([
        panel.age.fit(*af, y, g, t, q)[:, 1],
        panel.receipt.fit(*rf, y, g, t, q).mean(1)[:, 1],
        panel.spatial.scores(sx, ss, g, lane, pos, dom, y, t, q).mean(1)[:, 3],
        panel.manifest.fit(*mf, y, g, t, q).mean(1)[:, 2],
    ])
    all_q = np.ones(len(q), bool)
    old = np.zeros((len(q), 6), bool)
    old[:, [0, 1, 4, 5]] = (sign * common > 0) & np.column_stack([age[q], all_q, cabin[q], all_q])
    qt = q[paid[q] & (q >= len(y))]
    score = mixed_panel.paid_models(ep, g, y, t[paid[t]], hp, qt)
    paid_votes = score * np.where(parent[np.r_[hp, qt]], -1., 1.)[:, None] > 0
    keyed = pd.Index(np.r_[hp, qt]).get_indexer(q[paid[q]])
    assert (keyed >= 0).all()
    old[paid[q], 2:4] = paid_votes[keyed]
    latest = np.column_stack([
        panel.fields.fit(views, g, y, t, q).mean(1)[:, 1],
        panel.age_bands.fit(*ab, y, g, t, q)[0].mean(1)[:, 3],
        panel.stage.fit(*sf, y, g, t, q).mean(1)[:, 1, 1],
    ])
    trig = panel.triggers.fit(views, y, t, q)
    new = np.column_stack([(latest * sign > 0) & np.column_stack([all_q, age[q], age[q]]),
                           panel.triggers.decisions(trig, parent[q], conf[q])['both_directions']])
    return old, new, paid_votes[:len(hp)]


def run():
    start = monotonic()
    f, y, _, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    g = f.PassengerId.str[:4].to_numpy()
    index = pd.Index(ids)
    core = base['random'] == base['ordered']
    official = test_consensus(f, y, ids)
    for tag in folds:
        core &= same[tag] & np.r_[masks[tag]['hard'], official]
    known = np.ones(len(ids), bool)
    fee = f[FEES]
    positive = fee.gt(0).to_numpy()
    paid = positive.any(1)
    zero = ~paid & fee.notna().all(axis=1).to_numpy()
    mixed = positive[:, [1, 2]].any(1) & positive[:, [0, 3, 4]].any(1)
    other = ~(zero | mixed)
    known_age = f.Age.notna().to_numpy()
    known_cabin = f.Cabin.notna().to_numpy()
    rows = np.arange(len(ids))
    silent, covered = inventory(f, y, ids, folds, conf, base)
    expected = silent & ~covered & same['random'][:n] & same['ordered'][:n]
    names, old_bank = opinion_panels(f, y, ids, folds, base, known, paid)
    features = models(f, solo)
    OUT.mkdir(exist_ok=True)
    aligned = dict(ids=ids, y=y, historic=core)
    work = {}
    with np.load(panel.OUT / 'aligned.npz') as z, np.load(mixed_panel.OUT / 'aligned.npz') as m:
        for packet, key, population in [(z, 'zero', zero), (m, 'mixed', mixed)]:
            for k, val in [('ids', ids), ('y', y), (key, population), ('old_names', names)]:
                np.testing.assert_array_equal(packet[k], val)
        for j, (tag, fold) in enumerate(folds.items()):
            old = old_bank[j].copy()
            trigger = restore(panel.triggers.OUT.name, tag, fold, ids, y, known)
            new = np.column_stack([prior_votes(f, fold, tag, ids, y, base[tag]),
                                   panel.triggers.decisions(trigger, base[tag], conf)['both_directions']])
            for key, values in [('old', old), ('new', new)]:
                for source, subset in [(z, zero), (m, mixed)]:
                    cached = source[f'{tag}_{key}']
                    np.testing.assert_array_equal(cached[:n][subset[:n]], values[:n][subset[:n]])
                    target = subset & (rows >= n)
                    values[target] = cached[target]
            assigned = z[f'{tag}_fold']
            np.testing.assert_array_equal(assigned, m[f'{tag}_fold'])
            np.testing.assert_array_equal(assigned[:n], fold)
            seen = np.zeros(len(ids), bool)
            seconds, sentinels, paid_sentinels = [], 0, 0
            for k in range(8):
                t = np.flatnonzero(fold != k)
                with np.load(SEARCH / f'{tag}_{k}.npz') as packet:
                    qs = index.get_indexer(packet['ids'])
                np.testing.assert_array_equal(qs, np.flatnonzero(assigned == k))
                qt = qs[(qs >= n) & other[qs]]
                hp = qs[(qs < n) & paid[qs]]
                # Stratify held checks by parent direction and visible positive charges.
                held = np.sort(np.concatenate([qs[(qs < n) & other[qs] & (paid[qs] == p)
                                                  & (base[tag][qs] == b)][:4]
                                               for p in (False, True) for b in (False, True)]))
                q = np.r_[held, qt]
                assert not np.isin(g[t], g[q]).any()
                path = OUT / f'{tag}_{k}.npz'
                if not path.exists():
                    tic = monotonic()
                    a, b, p = predict(features, g, y, t, q, paid, hp, base[tag], conf, known_age, known_cabin)
                    np.testing.assert_array_equal(a[:len(held)], old[held])
                    np.testing.assert_array_equal(b[:len(held)], new[held])
                    np.testing.assert_array_equal(p, old[hp, 2:4])
                    np.savez_compressed(path, ids=ids[q], t=t, y=y[t], old=a, new=b, paid_ids=ids[hp],
                                        paid_sentinels=p, seconds=monotonic()-tic)
                with np.load(path) as cache:
                    for key, value in [('ids', ids[q]), ('t', t), ('y', y[t]), ('paid_ids', ids[hp]),
                                       ('paid_sentinels', old[hp, 2:4])]:
                        np.testing.assert_array_equal(cache[key], value)
                    np.testing.assert_array_equal(cache['old'][:len(held)], old[held])
                    np.testing.assert_array_equal(cache['new'][:len(held)], new[held])
                    old[qt] = cache['old'][len(held):]
                    new[qt] = cache['new'][len(held):]
                    seconds.append(float(cache['seconds']))
                seen[qt] = True
                sentinels += len(held)
                paid_sentinels += len(hp)
                print(tag, k, len(qt), round(seconds[-1], 1), flush=True)
            np.testing.assert_array_equal(seen, other & (rows >= n))
            work[tag] = dict(seconds_by_fold=seconds, refit_seconds=sum(seconds), sentinels=sentinels,
                             paid_sentinels=paid_sentinels)
            aligned[f'{tag}_old'], aligned[f'{tag}_new'] = old, new
        no_old = ~(aligned['random_old'] | aligned['ordered_old']).any(1)
        no_repeat = ~(aligned['random_new'] & aligned['ordered_new']).any(1)
        # The inventory's initial blind gate already excludes any repeated older objection.
        # Excluding every old objection in either allocation subsumes that first veto.
        np.testing.assert_array_equal((core & no_old)[:n], silent & same['random'][:n] & same['ordered'][:n])
        np.testing.assert_array_equal(~no_repeat[:n], covered)
        scope = core & no_old & no_repeat
        np.testing.assert_array_equal(scope[:n], expected)
        np.testing.assert_array_equal(scope & mixed & ~base['random'], m['scope199'])
        previous_zero = (zero & base['random'] & (base['random'] == base['ordered'])
                         & z['historic_random'] & z['historic_ordered']
                         & ~(z['random_old'] | z['ordered_old']).any(1)
                         & ~(z['random_new'] & z['ordered_new']).any(1))
        np.testing.assert_array_equal(scope & zero & base['random'],
                                      previous_zero & same['random'] & same['ordered'])
    assert (scope[:n] & (base['random'][:n] != y)).sum() == 512
    aligned['scope512'] = scope
    np.savez_compressed(OUT / 'aligned.npz', **aligned)
    with np.load(OUT / 'aligned.npz') as read:
        for k, value in aligned.items():
            np.testing.assert_array_equal(read[k], value)
    def summary(zone):
        keep = scope & zone
        return dict(train=int(keep[:n].sum()), errors=int((keep[:n] & (y != base['random'][:n])).sum()),
                    test=int(keep[n:].sum()))
    regions = dict(all=known, complete_zero=zero, mixed=mixed, no_recorded_spend_incomplete=(~paid & ~zero),
                   retail_only=(positive[:, [1, 2]].any(1) & ~mixed),
                   personal_only=(positive[:, [0, 3, 4]].any(1) & ~mixed))
    result = {k: dict(all=summary(v), parent_true=summary(v & base['random']),
                      parent_false=summary(v & ~base['random'])) for k, v in regions.items()}
    report = dict(method='Reuse every complete zero and mixed test receipt in its original booking fold. '
                  'Rebuild the six earlier and four later historical sources for every remaining test passenger. '
                  'Both paid sources abstain on records with no positive value. Check each training historical gate '
                  'and the final four-way agreement population against the preexisting local inventory, '
                  'and compare the existing complete zero and mixed gates row by row in both train and test.',
                  coverage=dict(total_test=len(ids)-n, cached_zero=int(zero[n:].sum()),
                                cached_mixed=int(mixed[n:].sum()), refit_other=int(other[n:].sum())),
                  work=work, regions=result, wall_seconds=monotonic()-start)
    REPORT.write_text(json.dumps(report, indent=2)+'\n')
    print(report['coverage'], result['all'], report['wall_seconds'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
