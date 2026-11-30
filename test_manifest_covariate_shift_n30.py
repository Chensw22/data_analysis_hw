"""Check whether observable train/test differences explain shared failures and test risk reweighting."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from tabicl_pair_evidence_n30 import TAGS

REPORT = ROOT / 'reports/nov23_matched_learning_curve/test_manifest_covariate_shift_n30.json'
OUT = ART / 'nov30_manifest_covariate_shift'


def domain_score(x, group, test):
    scores = np.full((len(x), 2), np.nan)
    for tr, val in GroupKFold(5, shuffle=True, random_state=63097).split(x, groups=group):
        assert not np.isin(group[tr], group[val]).any()
        for j, mdl in enumerate((LogisticRegression(C=.3, max_iter=350), boost())):
            mdl.fit(x[tr], test[tr])
            scores[val, j] = mdl.predict_proba(x[val])[:, 1]
    assert np.isfinite(scores).all()
    return scores


def main():
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f) for f in ('train.csv', 'test.csv')], ignore_index=True)
    x = np.column_stack(matrices(frame))
    with np.load(ART / 'nov30_release_and_protocol_disagreement/aligned.npz') as a:
        ids, y, b, known, later = (a[k] for k in ('ids','y','reference','known','later'))
        common = a['other_common'] | a['historical_quiet']
        quiet = common & ~(a['votes'].sum(0) >= 2).any(1)
    np.testing.assert_array_equal(frame.PassengerId.to_numpy(str), ids)
    n = len(y)
    test = np.arange(len(x)) >= n
    group = frame.PassengerId.str[:4].to_numpy()
    costs = frame[FEES].gt(0).to_numpy()
    zero = ~costs.any(1)
    mixed = costs[:, [1,2]].any(1) & costs[:, [0,3,4]].any(1)
    areas = dict(all=np.ones(len(x),bool), unanimous=quiet,
                 no_positive_predicted_true=quiet & zero & b, mixed_predicted_false=quiet & mixed & ~b)
    # Remove explicit split and passenger identifiers. All dimensions are raw passenger
    # measurements or label-free summaries of the complete manifest.
    probability = domain_score(x, group, test)
    prior_odds = test.mean() / (1 - test.mean())
    p = probability.mean(1)
    weights = (p / (1 - p) / prior_odds).clip(.25, 4)
    domain = {}
    for name, mask in areas.items():
        local = mask & ~test
        official = mask & test
        domain[name] = dict(train=int(local.sum()), test=int(official.sum()),
                            train_share=local.sum()/n, test_share=official.sum()/test.sum(),
                            area_auc=[roc_auc_score(test[mask], v[mask]) for v in probability.T],
                            weight_percentiles=np.quantile(weights[local], [.1,.5,.9]).tolist())
    OUT.mkdir(exist_ok=True)
    idx = pd.Index(ids)
    methods = {}
    intrinsic = {}
    for tag in TAGS:
        scores = np.full((len(x),2), np.nan)
        for k in range(8):
            with np.load(FOLDS / f'{tag}_{k}.npz') as z:
                tr = z['t']
                q = idx.get_indexer(z['ids'])
                np.testing.assert_array_equal(z['labels'], y[tr])
                assert (q >= 0).all() and np.isnan(scores[q]).all() and not np.isin(group[tr],group[q]).any()
            for j, sample_weight in enumerate((np.ones(len(tr)),weights[tr])):
                fit = boost().fit(x[tr], y[tr], sample_weight=sample_weight / sample_weight.mean())
                scores[q,j] = fit.predict(x[q], raw_score=True)
        assert np.isfinite(scores).all()
        np.savez_compressed(OUT / f'{tag}.npz', ids=ids, scores=scores, weights=weights)
        base, weighted = (scores >= 0).T
        methods[tag] = (base == b) & (weighted != b)
        intrinsic[tag] = (np.mean((scores[:n] >= 0) == y[:,None], axis=0)).tolist()
    methods['majority'] = np.stack(list(methods.values())).sum(0) >= 2
    wrong = y != b[:n]
    def stats(v,m):
        use = v & m
        return dict(all=count(use[:n],known,wrong), later=count(use[:n],later,wrong), test=int(use[n:].sum()))
    results = {tag:{k:stats(v,m) for k,m in areas.items()} for tag,v in methods.items()}
    results.update(domain=domain,intrinsic=intrinsic,
                   method='Unlabelled official test used only for domain membership and manifest features. '
                   'The domain classifiers are booking-cross-fitted; importance weights are the clipped '
                   'test/train density ratio. Compare original versus weighted supervised fits in exactly '
                   'the same outer folds. A candidate changes the incumbent only if reweighting reverses '
                   'a model that initially agreed with it. Unchanged observed distributions cannot exclude '
                   'unmeasured or conditional-outcome shift.')
    REPORT.write_text(json.dumps(results,indent=2) + '\n')
    print(domain, results['majority'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
