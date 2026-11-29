"""Replicate the dual-fit companion representation before freezing its deployment predictions."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from cabin_basket_champion_n29 import NAME as PARENT, source
from learned_travel_companions_n29 import OUT, fit, person
from paired_view_interactions_n28 import matrices
from tied_cabin_age_releases_n29 import data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME = 'proposal_n29_companion_embeddings'
SEEDS = (30347, 30631, 30817)


def edit(scores, b, eligible):
    signed = scores * np.where(b, -1., 1.)[:, None, None]
    ordinary, real, sham, _ = signed.mean(1).T
    return eligible & (signed[:, :, 1] > 0).all(1) & (ordinary <= 0) & (sham <= 0)


def replay(packet):
    p = packet['parent']
    flag = edit(packet['scores'], p >= .5, packet['eligible'])
    return np.where(flag, np.where(p == .5, np.nextafter(.5, 0), 1-p), p)


def run():
    f, y, g, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    x = np.column_stack(matrices(f))
    cat, obs = person(f)
    groups = f.PassengerId.str[:4].to_numpy()
    amounts = f[FEES].fillna(0).to_numpy()
    top = np.where(amounts.max(1) > 0, amounts.argmax(1), -1)
    hard = test_consensus(f, y, ids)
    results = {}
    def assess(raw, tag):
        b = base[tag][:n]
        candidate = edit(raw, b, same[tag][:n])
        known = masks[tag]['all']
        contested = known & ~masks[tag]['hard']
        return {key: count(candidate, which, b != y) for key, which in
                dict(all=known, historical_consensus=masks[tag]['hard'], previously_disputed=contested,
                     new_orders=masks[tag]['new_orders']).items()}

    for tag, fold in folds.items():
        raw = np.zeros((n, 2, 4))
        for k in range(8):
            q = np.flatnonzero(fold == k)
            with np.load(OUT / f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(z['ids'], ids[q])
                raw[q] = z['scores']
        results[tag] = assess(raw, tag)
    for seed in SEEDS:
        raw = np.zeros((n, 2, 4))
        for k, (t, q) in enumerate(GroupKFold(8, shuffle=True, random_state=seed).split(x[:n], groups=g)):
            path = OUT / f'replication_{seed}_{k}.npz'
            if not path.exists():
                scores = fit(x, cat, obs, groups, top, y, t, q)
                np.savez_compressed(path, ids=ids[q], t=t, labels=y[t], scores=scores)
            with np.load(path) as z:
                for name, val in [('ids', ids[q]), ('t', t), ('labels', y[t])]:
                    np.testing.assert_array_equal(z[name], val)
                raw[q] = z['scores']
        results[str(seed)] = assess(raw, 'random')
        print(seed, results[str(seed)], flush=True)
    with np.load(OUT / 'test.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids[n:])
        test = z['scores']
    p, b, digest = source(PARENT, f.iloc[n:])
    np.testing.assert_array_equal(b, base['random'][n:])
    eligible = same['random'][n:]
    flag = edit(test, b, eligible)
    report = dict(results=results, all_test=int(flag.sum()), disputed_test=int((flag & ~hard).sum()),
                  validation='The same passenger labels are reused across splits. Replications change the training sets of the challenger. The incumbent for the three additional splits retains its original random-fold decisions.')
    key = 'all'
    for scope in ('all', 'previously_disputed'):
        net = [results[str(seed)][scope]['fixed'] - results[str(seed)][scope]['harmed'] for seed in SEEDS]
        if min(net) > 0:
            key = scope
            break
    else:
        report['exported'] = False
        write(ROOT / 'reports/nov23_matched_learning_curve/companion_embeddings_replication.json', report)
        return
    eligible = eligible & (~hard if key == 'previously_disputed' else True)
    report.update(exported=True, selected_scope=key)
    write(ROOT / 'reports/nov23_matched_learning_curve/companion_embeddings_replication.json', report)
    dst = ART / NAME
    dst.mkdir(exist_ok=True)
    packet = dict(parent=p, ids=ids[n:], eligible=eligible, scores=test)
    frozen = dst / 'inputs.npz'
    np.savez_compressed(frozen, **packet)
    pred = replay(packet)
    with np.load(frozen) as z:
        again = replay(z)
    np.testing.assert_array_equal(pred, again)
    np.testing.assert_array_equal(pred >= .5, b ^ edit(test, b, eligible))
    csv = dst / 'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:], Transported=pred >= .5)).to_csv(csv, index=False)
    pd.DataFrame(dict(PassengerId=ids[n:], probability=pred, reload_probability=again)).to_csv(dst / 'test_probabilities.csv', index=False)
    check = validate_submission(csv, ROOT / 'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256') == check['sha256'] for v in (ROOT / 'reports').glob('*/online_attempts/*.json'))
    version = NAME.removeprefix('proposal_')
    for directory in (dst, ROOT / 'reports' / NAME):
        write(directory / 'manifest.json', dict(**check, version=version, parents={PARENT:digest},
              training_rows=n, model_sha256=sha256(frozen), changed=int(((pred >= .5) != b).sum()), reload_difference=0))
        write(directory / 'selection.json', dict(version=version, **report))
    print(check, flush=True)


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
