"""Model positive spending gaps above the second-largest charge relative to comparable passengers."""
import json

import lightgbm as lgb
import numpy as np
from scipy.special import logsumexp
from scipy.stats import genpareto
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from paired_view_interactions_n28 import matrices
from tied_cabin_age_releases_n29 import data


def features(frame):
    reg, _, berth, party = matrices(frame)
    values = frame[FEES].to_numpy()
    ordered = np.sort(np.nan_to_num(values), axis=1)
    top = np.argmax(np.nan_to_num(values), axis=1)
    gap = ordered[:, -1] - ordered[:, -2]
    eligible = np.isfinite(values).all(axis=1) & (gap > 0)
    other = values.copy()
    other[np.arange(len(frame)), top] = 0
    # The party field contains only companion spending. No target passenger bill magnitude leaks.
    x = np.c_[reg, berth, party, np.eye(len(FEES))[top], np.log1p(np.nan_to_num(other))]
    return x, top, np.log1p(gap), eligible


def distributions(residual, y, test, top, query_top):
    result = np.zeros((len(test), 3))
    for service in np.unique(query_top):
        q = query_top == service
        t = top == service
        threshold = np.quantile(residual[t], .75)
        grid = np.linspace(-10, threshold, 360)
        obs = test[q]
        tail = obs > threshold
        exceed = residual[t & (residual > threshold)] - threshold
        common_shape, _, common_scale = genpareto.fit(exceed, floc=0)
        rows = []
        for c in (0, 1):
            vals = residual[t & (y == c)]
            body = vals[vals <= threshold]
            excess = vals[vals > threshold] - threshold
            tp = (len(excess) + 1) / (len(vals) + 2)
            # Lower tail uses a reflected kernel at the boundary of the conditional body.
            diff = (grid[:, None] - body) / .25
            reflect = (grid[:, None] - (2 * threshold - body)) / .25
            density = np.logaddexp(logsumexp(-.5 * diff**2, axis=1),
                                   logsumexp(-.5 * reflect**2, axis=1))
            density -= np.log(len(body) * .25 * np.sqrt(2 * np.pi))
            score = np.interp(obs, grid, density) + np.log1p(-tp)
            empirical = score.copy()
            simple = score.copy()
            neutral = score.copy()
            if tail.any():
                shape, _, scale = genpareto.fit(excess, floc=0) if len(excess) >= 15 else (common_shape, 0, common_scale)
                # Shrink small cell fits and truncate near-zero likelihoods from finite endpoints.
                weight = len(excess) / (len(excess) + 30)
                shape = weight * shape + (1 - weight) * common_shape
                scale = weight * scale + (1 - weight) * common_scale
                excess_q = obs[tail] - threshold
                empirical[tail] = np.log(tp) + genpareto.logpdf(excess_q, shape, scale=scale).clip(min=-12)
                simple[tail] = np.log(tp) + genpareto.logpdf(excess_q, 0, scale=scale).clip(min=-12)
                neutral[tail] = np.log(tp) + genpareto.logpdf(excess_q, common_shape, scale=common_scale).clip(min=-12)
            rows.append(np.column_stack([empirical, simple, neutral]))
        result[q] = rows[1] - rows[0]
    return result


def fit(x, top, amount, y, groups, t, q):
    inner = np.zeros(len(t))
    query = []
    for a, h in GroupKFold(3, shuffle=True, random_state=30821).split(t, groups=groups[t]):
        rp = lgb.LGBMRegressor(objective='quantile', alpha=.5, num_leaves=12, min_child_samples=30,
                               n_estimators=115, learning_rate=.05, reg_lambda=4, n_jobs=2, verbosity=-1)
        rp.fit(x[t[a]], amount[t[a]])
        inner[h] = rp.predict(x[t[h]])
        query.append(rp.predict(x[q]))
    prior = tree().fit(x[t], y[t]).predict(x[q], raw_score=True)
    direct = tree().fit(np.c_[x[t], amount[t]], y[t]).predict(np.c_[x[q], amount[q]], raw_score=True)
    likelihood = np.mean([distributions(amount[t] - inner, y[t], amount[q] - v, top[t], top[q])
                          for v in query], axis=0)
    return np.c_[prior, direct, prior[:, None] + likelihood]


def run():
    frame, y, groups, ids, folds, conf, parents, masks, solo, same = data()
    x, top, amount, eligible = features(frame)
    n = len(y)
    out = ART / 'nov29_exceptional_service_gap'
    out.mkdir(exist_ok=True)
    report = {'services': list(FEES), 'method': 'Use only complete bills with a unique largest service. Estimate its log gap to the next-largest service relative to a median from held-out bookings. Model the class-specific residual distribution with a boundary-corrected body density and a generalized Pareto upper tail. Compare a shared upper-tail density, an exponential tail, and direct tree classification.', 'splits': {}}
    for tag, fold in folds.items():
        scores = np.zeros((len(ids), 5))
        for k in range(9):
            t = np.flatnonzero((fold != k) & eligible[:n])
            q = np.flatnonzero((fold == k) & eligible[:n]) if k < 8 else n + np.flatnonzero(eligible[n:])
            assert not np.isin(groups[t], frame.PassengerId.iloc[q].str[:4]).any()
            path = out / (f'{tag}_{k}.npz' if k < 8 else 'test.npz')
            if not path.exists():
                raw = fit(x, top, amount, y, groups, t, q)
                np.savez_compressed(path, ids=ids[q], t=t, y=y[t], scores=raw)
            with np.load(path) as z:
                for key, v in [('ids', ids[q]), ('t', t), ('y', y[t])]:
                    np.testing.assert_array_equal(z[key], v)
                scores[q] = z['scores']
        assert np.isfinite(scores).all()
        b = parents[tag]
        sign = np.where(b, -1., 1.)
        prior, direct, tail, exp, blind = (scores * sign[:, None]).T
        cases = eligible & same[tag]
        opposed = tail > 0
        rules = dict(distribution=opposed, both_models=opposed & (direct > 0),
                     amount_decides=opposed & (prior <= 0), tail_decides=opposed & (blind <= 0),
                     two_tail_models=opposed & (exp > 0) & (blind <= 0),
                     increment=opposed & (tail - direct > conf))
        results = {}
        for rule, use in rules.items():
            results[rule] = {}
            for key, domain in dict(all=eligible,unreached=np.isin(top,[0,3,4])).items():
                flag = cases & use & domain
                result = {s: count(flag[:n], m, b[:n] != y) for s, m in masks[tag].items()}
                result['test'] = int(flag[n:].sum())
                results[rule][key] = result
        report['splits'][tag] = results
        print(tag, [(k, v['unreached']['all'],v['unreached']['hard'],v['unreached']['test']) for k,v in results.items()], flush=True)
    path = ROOT / 'reports/nov23_matched_learning_curve/exceptional_service_gap.json'
    path.write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
