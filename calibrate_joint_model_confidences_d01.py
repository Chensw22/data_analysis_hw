"""Test whether magnitudes and correlations of six forecast scores identify collective errors."""
import json

import numpy as np
import pandas as pd
from scipy.special import ndtri
from sklearn.covariance import OAS
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_local_manifest_contexts_d01 import TAGS
from pool_aligned_spatial_and_weighted_models_d01 import OUT as SCORES
from inventory_support_model_disagreements_d01 import OUT as PREVIOUS
from six_scored_releases_d01 import load

OUT = ART / 'dec01_calibrate_joint_model_confidences'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/calibrate_joint_model_confidences_d01.json'


def normal_ranks(x, train):
    columns = []
    for col in x.T:
        reference = np.sort(col[train])
        midrank = (reference.searchsorted(col) + reference.searchsorted(col, side='right')) / 2
        columns.append(ndtri((midrank + .5) / (len(train) + 1)))
    return np.column_stack(columns)


def gaussian_score(model, x):
    residual = x - model.location_
    logdet = np.linalg.slogdet(model.covariance_)[1]
    return -.5 * (np.sum((residual @ model.precision_) * residual, axis=1) + logdet)


def run():
    ids, y, base, known, later, six, _ = load()
    n = len(y)
    group = pd.Series(ids).str[:4]
    size = group.map(group.value_counts()).to_numpy()
    wrong = y != base[:n]
    early = np.r_[known & ~later, np.zeros(len(ids) - n, bool)]
    with np.load(PREVIOUS/'aligned.npz') as d:
        np.testing.assert_array_equal(ids, d['ids'])
        quiet = six & ~d['votes'].any(1)
        previous = d['parent']
    def stats(v):
        areas = dict(all=known, shared=known & six[:n], quiet=known & quiet[:n], late=later,
                     solo=known & (size[:n]==1), multi=known & (size[:n]>1))
        return {k:count(v[:n],m,wrong) for k,m in areas.items()} | {'test':int(v[n:].sum())}
    results, flags = {}, []
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        with np.load(SCORES/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            fold = z['fold']
            direction = np.where(previous == base, 1., -1.)[:,None]
            x = np.column_stack([z['plain'], z['candidate']])*direction
        inner = allocation(group, tag+'confidence-density', 4)
        prob = np.full((len(ids),2),np.nan)
        for k in range(4):
            for j in range(4):
                for side in (False, True):
                    domain = (fold==k) & (base==side) & six
                    t = np.flatnonzero(early & domain & (inner!=j) & (inner!=(j+1)%4))
                    cal = np.flatnonzero(early & domain & (inner==(j+1)%4))
                    q = np.flatnonzero(domain & (inner==j))
                    assert not np.isin(group[t],group[q]).any() and not np.isin(group[cal],group[q]).any()
                    z = normal_ranks(x,t)
                    # Fit separate second moments to catch the case where all six vote
                    # the same way but their confidence pattern resembles past errors.
                    right = OAS().fit(z[t[~wrong[t]]])
                    missed = OAS().fit(z[t[wrong[t]]])
                    score = gaussian_score(missed,z) - gaussian_score(right,z)
                    linear = LogisticRegression(C=.3,max_iter=300).fit(z[t],wrong[t]).decision_function(z)
                    for col, raw in enumerate((linear,score)):
                        calibrator = LogisticRegression(C=1,max_iter=200).fit(raw[cal,None],wrong[cal])
                        prob[q,col] = calibrator.predict_proba(raw[q,None])[:,1]
        assert np.isfinite(prob[six]).all()
        flags.append(prob>.5)
        results[tag] = {'linear':stats(prob[:,0]>.5),'class_covariance':stats(prob[:,1]>.5)}
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,prob=prob)
    stable = np.stack(flags).sum(axis=0)>=2
    results['repeated'] = dict(linear=stats(stable[:,0]), class_covariance=stats(stable[:,1]),
                               both=stats(stable.all(axis=1)))
    REPORT.write_text(json.dumps(dict(reference=59194640, results=results, method=
        'In each outer holdout and release decision direction, train on two disjoint sets of earlier orders, '
        'calibrate on a third set, and apply only to the fourth set. Compare linear log odds with two '
        'class-dependent shrinkage Gaussian distributions, after mapping each base score to training ranks. '
        'All six released decisions are required to match. Their historical development reused local labels.'
    ),indent=2)+'\n')
    print(results['repeated'])


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
