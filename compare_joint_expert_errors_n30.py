"""Learn the joint distribution of six held-out model scores given the incumbent error state."""
import json

import numpy as np
from scipy.linalg import solve_triangular
from sklearn.covariance import LedoitWolf
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from learn_model_disputes_n30 import ART, ROOT, count, folds, held_calibration, inputs
from tabicl_pair_evidence_n30 import TAGS

OUT = ART / 'nov30_joint_expert_errors'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_joint_expert_errors_n30.json'


def log_density(x, mean, covariance):
    chol = np.linalg.cholesky(covariance + 1e-6 * np.eye(len(mean)))
    centered = solve_triangular(chol, (x - mean).T, lower=True)
    return -np.log(np.diag(chol)).sum() - .5 * (centered ** 2).sum(axis=0)


def log_odds(x, error, bank, query):
    scaler = StandardScaler().fit(x[bank])
    bank_x = scaler.transform(x[bank])
    test_x = scaler.transform(x[query])
    groups = [bank_x[error[bank] == label] for label in (False, True)]
    means = [a.mean(axis=0) for a in groups]
    sizes = np.array([len(a) for a in groups])
    assert sizes.min() >= 2
    covs = [LedoitWolf().fit(a).covariance_ for a in groups]
    shared = np.average(covs, weights=sizes, axis=0)
    # The shared and diagonal comparisons separate correlation from differences
    # in covariance between correct and incorrect decisions.
    results = []
    for pair in ([shared, shared], [np.diag(np.diag(c)) for c in covs], covs):
        log_mass = [np.log(size) + log_density(test_x, mean, cov)
                    for size, mean, cov in zip(sizes, means, pair)]
        results.append(log_mass[1] - log_mass[0])
    return np.column_stack(results)


def run():
    ids, y, _, _, margin, masks, hard, group, _ = inputs()
    n = len(y)
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        reference = archive['reference']
        common = archive['other_common']
        quiet = archive['historical_quiet']
    wrong = y != reference[:n]
    OUT.mkdir(exist_ok=True)
    plans = {}
    for tag in TAGS:
        scores = np.full((len(ids), 3), np.nan)
        for q, expert in folds(tag, ids, y, group):
            local = q[q < n]
            features = np.column_stack((np.log1p(margin[q]), expert))
            for bank, query in held_calibration(local, group[q], n, 52017):
                for outcome in (False, True):
                    train = bank[(reference[q[bank]] == outcome) & masks['all'][q[bank]]]
                    ask = query[reference[q[query]] == outcome]
                    if len(ask):
                        scores[q[ask]] = log_odds(features, wrong[local], train, ask)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, scores=scores)
        shared, independent, correlated = (scores > 0).T
        plans[tag] = dict(shared=shared, independent=independent, correlated=correlated,
                          confirmed=correlated & shared, covariance_only=correlated & ~independent & ~shared)
    per_split = list(plans.values())
    plans['majority'] = {k: np.stack([bank[k] for bank in per_split]).sum(0) >= 2 for k in per_split[0]}
    areas = dict(all=np.ones(len(ids), bool), previously_disputed=common, historical_quiet=quiet,
                 most_persistent=hard)
    def measure(v, area):
        use = v & area
        return dict(all=count(use[:n], masks['all'], wrong), later=count(use[:n], masks['later'], wrong),
                    test=int(use[n:].sum()))
    result = {tag: {k: {d: measure(v, area) for d, area in areas.items()} for k, v in sets.items()}
              for tag, sets in plans.items()}
    result['method'] = ('Six model logits plus log1p of the proxy margin. Within each incumbent decision, '
                        'fit Gaussian models to correct and wrong decisions, on other bookings from the same '
                        'held-out fold. Compare shared covariance, class-specific diagonal and full shrunk '
                        'covariance. The incumbent is a retrospectively replayed selected model.')
    REPORT.write_text(json.dumps(result, indent=2) + '\n')
    print({k: v['all'] for k, v in result['majority'].items()})


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
