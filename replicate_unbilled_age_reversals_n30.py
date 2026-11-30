"""Measure recurrence of age-driven changes across booking-held fits on all zero-charge passengers."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import NAME as PARENT, source
from matched_age_response_surface_n30 import design, fit
from remaining_shared_misses_after_panels_n29 import repeated_objections
from route_consensus_age_receipt_n30 import membership
from three_tied_releases_n30 import data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_n30_repeated_unbilled_age'
SEED = 31147


def votes(raw, parent, conf):
    prior, actual = (raw[:, :, :2] * np.where(parent, -1., 1.)[None, :, None]).transpose(2, 0, 1)
    crossing = (actual > 0) & (prior <= 0)
    return {'cross': crossing, 'over_margin': crossing & (actual - prior > conf)}


def replay(packet):
    parent = packet['parent']
    change = votes(packet['scores'], parent >= .5, packet['conf'])[str(packet['kind'])].sum(0) >= int(packet['votes'])
    return np.where(change & packet['eligible'], np.where(parent == .5, np.nextafter(.5, 0), 1-parent), parent)


def run():
    frame, y, g, ids, original, conf, base, masks, solo, same = data()
    n = len(y)
    parent = base['random']
    core, older = repeated_objections(frame, y, ids, original, conf, base, masks, solo, same)
    eligible = frame.Age.notna().to_numpy() & ~frame[FEES].gt(0).any(axis=1).to_numpy()
    eligible &= same['random'] & same['ordered'] & (parent == base['ordered'])
    features = design(frame)[:5]
    groups = frame.PassengerId.str[:4].to_numpy()
    extra = np.empty(n, int)
    for k, (_, h) in enumerate(GroupKFold(8, shuffle=True, random_state=SEED).split(g, groups=g)):
        extra[h] = k
    folders = ART/'nov30_unbilled_age_recurrence'
    folders.mkdir(exist_ok=True)
    all_scores = []
    for tag, fold in dict(original, **{str(SEED):extra}).items():
        test_fold = membership(groups[n:], tag, g, fold)
        scores = np.zeros((len(ids), 2))
        for k in range(8):
            t = np.flatnonzero(fold != k)
            h = np.flatnonzero((fold == k) & eligible[:n])
            q = n + np.flatnonzero((test_fold == k) & eligible[n:])
            ix = np.r_[h, q]
            assert not np.isin(groups[t], groups[ix]).any()
            path = folders/f'{tag}_{k}.npz'
            if not path.exists():
                train_queries = h if tag not in original else h[:2]
                pred = fit(*features, y, groups, t, np.r_[train_queries, q])[:, :2]
                if tag in original:
                    with np.load(ART/'nov30_matched_age_response_surface'/f'{tag}_{k}.npz') as z:
                        np.testing.assert_array_equal(z['t'], t)
                        loc = pd.Index(z['ids']).get_indexer(ids[h])
                        assert (loc >= 0).all()
                        local = z['scores'][loc, :2]
                    np.testing.assert_allclose(local[:len(train_queries)], pred[:len(train_queries)], atol=1e-7)
                    pred = np.vstack([local, pred[len(train_queries):]])
                np.savez_compressed(path, t=t, ids=ids[ix], labels=y[t], scores=pred)
            with np.load(path) as z:
                for key, val in [('t', t), ('ids', ids[ix]), ('labels', y[t])]:
                    np.testing.assert_array_equal(z[key], val)
                scores[ix] = z['scores']
        all_scores.append(scores)
    raw = np.stack(all_scores)
    selections = {}
    for kind, ballots in votes(raw, parent, conf).items():
        for need in (1, 2, 3):
            selections[f'{kind}_{need}'] = (ballots.sum(0) >= need) & eligible
        selections[f'{kind}_new_seed'] = ballots[-1] & eligible
    results = {}
    for name, flag in selections.items():
        row = {s: count(flag[:n], m, parent[:n] != y) for s, m in dict(all=masks['random']['all'],
            new_orders=masks['random']['new_orders'], common=core, unchallenged=core & ~older.any(1)).items()}
        row['test'] = int(flag[n:].sum())
        row['changed_bookings'] = int(len(np.unique(g[flag[:n] & masks['random']['all']])))
        results[name] = row
        print(name, row['all'], row['new_orders'], row['common'], row['test'], flush=True)
    report = dict(results=results, method='On visibly zero-charge records with observed age and a common incumbent '
        'decision, use an age-induced sign reversal on at least one, two, or all three whole-order fits. The third split '
        'uses a new grouped seed. Test predictions use the same training size and deterministic booking routing as validation.',
        limitation='The passenger labels, baseline and older development folds are shared. Historical-new orders are a subgroup; '
        'counts overlap between splits. Only the test file receives an official score.')
    write(ROOT/'reports/nov23_matched_learning_curve/replicated_unbilled_age_n30.json', report)
    choices = []
    for kind in ('cross', 'over_margin'):
        for need in (2, 3):
            r = results[f'{kind}_{need}']
            gain = r['all']['fixed'] - r['all']['harmed']
            fresh = r['new_orders']['fixed'] - r['new_orders']['harmed']
            if r['test'] and gain > 0 and fresh >= 0:
                choices.append((gain, fresh, need, kind))
    if not choices:
        return
    _, _, need, kind = max(choices)
    p, reference, digest = source(PARENT, frame.iloc[n:])
    np.testing.assert_array_equal(reference, parent[n:])
    dst = ART/NAME
    dst.mkdir(exist_ok=True)
    model = dst/'inputs.npz'
    packet = dict(parent=p, ids=ids[n:], scores=raw[:, n:], conf=conf[n:], eligible=eligible[n:], votes=need, kind=kind)
    np.savez_compressed(model, **packet)
    pred = replay(packet)
    np.testing.assert_array_equal((pred >= .5) != reference, selections[f'{kind}_{need}'][n:])
    with np.load(model) as z:
        again = replay(z)
    np.testing.assert_array_equal(again, pred)
    csv = dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=pred >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=pred, reload_probability=again)).to_csv(dst/'test_probabilities.csv', index=False)
    check = validate_submission(csv, ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256') == check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version = NAME.removeprefix('proposal_')
    for directory in (dst, ROOT/'reports'/NAME):
        write(directory/'manifest.json', dict(**check, version=version, training_rows=n, parents={PARENT:digest},
              model_sha256=sha256(model), changed=int(((pred >= .5) != reference).sum()), reload_difference=0))
        write(directory/'selection.json', dict(version=version, selected=f'{kind}_{need}', **report))


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
