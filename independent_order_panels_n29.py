"""Ask whether disjoint samples of labeled orders support the same change, then learn when to trust them."""
import json
from itertools import combinations

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from audit_shared_failure_directions_n29 import test_consensus
from complementary_error_coverage_n29 import load
from shared_view_failure_state_n29 import design, feature_pack, likelihood_model
from tied_cabin_age_releases_n29 import data


OUT = ART / 'nov29_independent_order_panels'


def panel(views, context, y, groups, t, q):
    assert not np.isin(groups[t], groups[q]).any()
    inner = np.empty((len(t), 4))
    query = []
    for a, h in GroupKFold(2, shuffle=True, random_state=30703).split(t, groups=groups[t]):
        raw = []
        pred_rows = np.r_[t[h], q]
        for j, x in enumerate(views):
            model = tree().set_params(n_estimators=105, num_leaves=11, min_child_samples=24)
            model.fit(x[t[a]], y[t[a]])
            score = model.predict_proba(x[pred_rows])[:, 1]
            inner[h, j] = score[:len(h)]
            raw.append(score[len(h):])
        query.append(np.column_stack(raw))
    x = feature_pack(context[t], inner)
    prior = LogisticRegression(C=.4, solver='newton-cholesky').fit(x, y[t])
    classes = []
    for c in (0, 1):
        sel = y[t] == c
        classes.append(likelihood_model(x[sel], ((inner[sel] >= .5) != c).astype(float), True))
    scores = []
    for p in query:
        xx = feature_pack(context[q], p)
        ll = [model(xx, ((p >= .5) != c).astype(float)) for c, model in enumerate(classes)]
        scores.append(np.c_[prior.decision_function(xx) + ll[1] - ll[0], logit(p.clip(.006, .994))])
    return np.mean(scores, axis=0)


def pair_features(a, b, context):
    avg = (a + b) / 2
    spread = np.abs(a - b)
    # Learn from the signed candidate's record whether a repeatable challenge is correct.
    sign = np.where(avg[:, 0] >= 0, 1., -1.)
    orientation = avg * sign[:, None]
    return np.c_[orientation, spread, sign, context, context * sign[:, None],
                 orientation[:, :1] * context, orientation[:, -1:] * context]


def fit_fold(views, ctx, y, groups, t, q):
    splits = [t[h] for _, h in GroupKFold(3, shuffle=True, random_state=30719).split(t, groups=groups[t])]
    banks = []
    for bank in splits:
        other = np.setdiff1d(t, bank)
        rows = np.r_[other, q]
        raw = np.full((len(groups), 5), np.nan)
        raw[rows] = panel(views, ctx, y, groups, bank, rows)
        banks.append(raw)
    train_features, train_labels, train_weights = [], [], []
    query_features, signs = [], []
    for i, j in combinations(range(3), 2):
        h = splits[3 - i - j]
        a, b = banks[i], banks[j]
        assert np.isfinite(a[h]).all() and np.isfinite(b[h]).all()
        train_features.append(pair_features(a[h], b[h], ctx[h]))
        candidate = a[h, 0] + b[h, 0] >= 0
        train_labels.extend(candidate == y[h])
        # Increase influence of the difficult, contested part of the sample without using outcomes.
        strength = np.abs((a[h, 0] + b[h, 0]) / 2)
        train_weights.extend(1 / (1 + strength))
        query_features.append(pair_features(a[q], b[q], ctx[q]))
        signs.append(np.where(a[q, 0] + b[q, 0] >= 0, 1., -1.))
    scaler = StandardScaler().fit(np.vstack(train_features))
    referee = LogisticRegression(C=.05, max_iter=250).fit(
        scaler.transform(np.vstack(train_features)), train_labels, sample_weight=train_weights)
    calibrated = [s * referee.decision_function(scaler.transform(x)) for s, x in zip(signs, query_features)]
    return np.stack([bank[q] for bank in banks], axis=1), np.column_stack(calibrated)


def run():
    frame, y, g, ids, folds, conf, base, masks, solo, agree = data()
    n = len(y)
    groups = frame.PassengerId.str[:4].to_numpy()
    views, ctx = design(frame, solo)
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    hard_test = test_consensus(frame, y, ids)
    OUT.mkdir(exist_ok=True)
    report = {'design': 'Three completely disjoint sets of training bookings. Each bank makes four internally cross-fitted source predictions and learns two conditional likelihoods. Calibrate each pair on the excluded third bank. All three banks and referee exclude each outer validation order. Same construction on all training orders at deployment.', 'results': {}}
    for tag, fold in folds.items():
        raw, calibrated = np.empty((len(ids), 3, 5)), np.empty((len(ids), 3))
        for k in range(9):
            t = np.flatnonzero(fold != k)
            q = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(ids))
            path = OUT / (f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not path.exists():
                a, b = fit_fold(views, ctx, y, groups, t, q)
                np.savez_compressed(path, t=t, q=q, y=y[t], ids=ids[q], raw=a, calibrated=b)
            with np.load(path) as z:
                for name, val in [('t', t), ('q', q), ('y', y[t]), ('ids', ids[q])]:
                    np.testing.assert_array_equal(z[name], val)
                raw[q], calibrated[q] = z['raw'], z['calibrated']
            print(tag, k, flush=True)
        b = base[tag]
        sign = np.where(b, -1., 1.)
        joint = raw[:, :, 0] * sign[:, None]
        both = (joint > 0).all(1)
        endorsed = (calibrated * sign[:, None] > 0).all(1)
        standard = load('shared_view_failure_state', tag, ids, y)[:, :, 1].mean(1) * sign > 0
        hard = np.r_[masks[tag]['hard'], hard_test] & agree[tag]
        rules = dict(majority=(joint > 0).sum(1) >= 2, three_banks=both,
                     endorsed=endorsed, endorsed_repeated=endorsed & both,
                     endorsed_full=endorsed & standard, endorsed_all=both & endorsed & standard)
        result = {}
        for name, flag in rules.items():
            flag = flag & agree[tag]
            row = {s: count(flag[:n], m & agree[tag][:n], b[:n] != y) for s, m in masks[tag].items()}
            row['hard_by_direction'] = {
                s: count(flag[:n], hard[:n] & m[:n], b[:n] != y)
                for s, m in dict(transported=~b, not_transported=b, paying=paid, no_positive=~paid).items()}
            row['test'] = int(flag[n:].sum())
            row['hard_test'] = int((flag & hard)[n:].sum())
            result[name] = row
        report['results'][tag] = result
        print(tag, [(k, v['all'], v['hard'], v['hard_test']) for k, v in result.items()], flush=True)
    (ROOT / 'reports/nov23_matched_learning_curve/independent_order_panels.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
