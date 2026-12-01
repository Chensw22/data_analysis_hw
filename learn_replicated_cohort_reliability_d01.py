"""Estimate cohort-specific evidence reliability from disjoint groups of orders."""

import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load

OUT = ART / 'dec01_learn_replicated_cohort_reliability'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/learn_replicated_cohort_reliability_d01.json'
TAGS = ('cohort-58753', 'cohort-16141', 'contiguous')
ARMS = ('full', 'global', 'fixed_shrinkage', 'replicated_bias', 'replicated_reliability', 'replicated_joint')


def cohorts(frame, groups):
    fees = frame[FEES]
    marks = fees.gt(0)
    berth = frame.Cabin.str.split('/', expand=True)
    size = pd.Series(groups).map(pd.Series(groups).value_counts()).clip(upper=4)
    child = frame.Age.lt(13).groupby(groups).transform('any')
    return {
        'origin_sleep': [frame.HomePlanet, frame.CryoSleep],
        'route': [frame.HomePlanet, frame.Destination],
        'berth_side': [berth[0], berth[2]],
        'receipt_types': [marks.iloc[:, [1, 2]].sum(1), marks.iloc[:, [0, 3, 4]].sum(1)],
        'receipt_observation': [fees.isna().any(axis=1), marks.sum(axis=1), frame.CryoSleep],
        'booking': [size, child],
        'life_stage_receipt': [pd.cut(frame.Age, [-1, 12, 21, 39, 60, 99]), marks.any(axis=1)],
    }


def encode_cohorts(frame, groups):
    coded = {}
    for name, columns in cohorts(frame, groups).items():
        parts = [column.astype('string').fillna('?').to_numpy(str) for column in columns]
        key = parts[0]
        for part in parts[1:]:
            key = np.char.add(np.char.add(key, '|'), part)
        _, encoded = np.unique(key, return_inverse=True)
        coded[name] = encoded
    return coded


def logistic(x, target, offset, penalty):
    def objective(weights):
        logit = offset + x @ weights
        loss = (np.logaddexp(0, logit) - target * logit).sum()
        grad = x.T @ (expit(logit) - target)
        return loss + .5 * np.dot(penalty, weights**2), grad + penalty * weights
    fit = minimize(objective, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter': 400})
    if not fit.success:
        raise ValueError(fit.message)
    return fit.x


def source_scores(views, y, groups, train, query, inner):
    fit_scores = np.full((len(train), len(views)), np.nan)
    query_scores = []
    for k in range(3):
        bank = inner[train] == k
        ctx, held = train[~bank], train[bank]
        assert not np.isin(groups[ctx], groups[held]).any()
        to_score = np.r_[held, query]
        prediction = np.column_stack([
            boost().fit(x[ctx], y[ctx]).predict(x[to_score], raw_score=True)
            for x in views
        ]).clip(-8, 8)
        fit_scores[bank] = prediction[:len(held)]
        query_scores.append(prediction[len(held):])
    assert np.isfinite(fit_scores).all()
    return fit_scores, np.stack(query_scores)


def replication_variance(codes, slopes, prob, truth, banks, levels):
    """Score-based moment estimate of shared effect size from three disjoint label banks."""
    moments = []
    variance = prob * (1 - prob)
    for bank in range(3):
        ix = banks == bank
        numerators = []
        informations = []
        for local in slopes.T:
            numerators.append(np.bincount(codes[ix], weights=(local*(truth - prob))[ix], minlength=levels))
            informations.append(np.bincount(codes[ix], weights=(local**2*variance)[ix], minlength=levels))
        info = np.stack(informations, axis=1)
        moments.append((np.stack(numerators, axis=1)/(2 + info), info))
    deviations = 0
    support = 0
    for a, b in [(0, 1), (0, 2), (1, 2)]:
        ma, ia = moments[a]
        mb, ib = moments[b]
        weight = np.minimum(np.minimum(ia, ib), 30)
        deviations = deviations + (ma * mb * weight).sum(0)
        support = support + weight.sum(0)
    return (deviations/np.maximum(support, 1)).clip(.003, .5)


def terms(raw):
    return np.c_[np.ones(len(raw)), (raw[:, 1:] - raw[:, :1]).clip(-5, 5)]


def sparse_design(codes, local, widths, columns):
    built = []
    for name, code in codes.items():
        for term in columns:
            built.append(csr_matrix((local[:, term], (np.arange(len(code)), code)), shape=(len(code), widths[name])))
    return hstack(built, format='csr')


def predict_fold(views, codes, y, groups, train, query, inner, moment_bank):
    assert not np.isin(groups[train], groups[query]).any()
    training, held = source_scores(views, y, groups, train, query, inner)
    global_features = np.c_[np.ones(len(train)), training]
    coef = logistic(global_features, y[train], np.zeros(len(train)), np.array([3., 9., 9., 9.]))
    pooled = global_features @ coef
    held_global = [np.c_[np.ones(len(query)), head] @ coef for head in held]
    width = {key: int(v.max()) + 1 for key, v in codes.items()}
    local_train = terms(training)
    learn_code = {key: code[train] for key, code in codes.items()}
    score_code = {key: code[query] for key, code in codes.items()}
    variances = {key: replication_variance(code, local_train, expit(pooled), y[train], moment_bank[train], width[key])
                 for key, code in learn_code.items()}
    predictions = [held[:, :, 0].mean(0), np.mean(held_global, axis=0)]
    for columns, fixed in [((0, 1, 2), True), ((0,), False), ((1, 2), False), ((0, 1, 2), False)]:
        design = sparse_design(learn_code, local_train, width, columns)
        prior = np.concatenate([np.repeat(25. if fixed else 1/variances[key][j], width[key])
                                for key in codes for j in columns])
        correction = logistic(design, y[train], pooled, prior)
        forecasts = [native + sparse_design(score_code, terms(head), width, columns) @ correction
                     for native, head in zip(held_global, held, strict=True)]
        predictions.append(np.mean(forecasts, axis=0))
    return np.column_stack(predictions), {key: value.tolist() for key, value in variances.items()}


def run():
    ids, y, parent, known, later, common, quiet, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/filename) for filename in ('train.csv','test.csv')],
                      ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    early = ~np.isin(groups[:n], groups[:n][later])
    reg, bill, berth, party = matrices(frame)
    views = [np.c_[reg, bill, berth, party], bill, np.c_[reg, berth, party]]
    strata = encode_cohorts(frame, groups)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        anchor = np.where(parent, 1., -1.) * archive['conf']
    wrong = y != parent[:n]
    def summarize(change):
        domains = dict(all=known, common=known&common[:n], persistent=known&quiet[:n], later=later)
        return {key: count(change[:n], mask, wrong) for key, mask in domains.items()} | {'test': int(change[n:].sum())}
    OUT.mkdir(exist_ok=True)
    reports = {}
    rules = []
    for tag in TAGS:
        fold = groups*4//(groups.max()+1) if tag == 'contiguous' else allocation(groups, tag, 4)
        inner = allocation(groups, tag+'-source', 3)
        moment_bank = allocation(groups, tag+'-moment', 3)
        predict = np.empty((len(ids), len(ARMS)))
        details = []
        for k in range(4):
            train = np.flatnonzero(early & (fold[:n] != k))
            query = np.flatnonzero(fold == k)
            predict[query], priors = predict_fold(views, strata, y, groups, train, query, inner, moment_bank)
            details.append(priors)
        assert np.isfinite(predict).all()
        full, global_readout, fixed, bias, reliability, joint = (predict >= 0).T
        edits = dict(native_joint=joint != parent, novel_joint=(joint != parent)&(global_readout == parent),
                     evidence_only=(joint != parent)&(global_readout == parent)&(fixed == parent)&(bias == parent),
                     reliability_agrees=(joint != parent)&(reliability != parent)&(global_readout == parent),
                     anchored=(joint != parent)&(((anchor + predict[:,-1] - predict[:,1])>=0) != parent))
        rules.append(edits)
        reports[tag] = dict(outcomes=dict(zip(ARMS, ((predict[:n][known]>=0)==y[known,None]).sum(0).tolist(), strict=True)),
                            rules={key: summarize(value) for key,value in edits.items()}, prior_variances=details)
        print(tag,reports[tag]['outcomes'],reports[tag]['rules']['novel_joint'],flush=True)
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=predict,fold=fold,**edits)
    stable = {key: np.stack([result[key] for result in rules]).sum(0)>=2 for key in rules[0]}
    reports['repeated'] = {key: summarize(value) for key,value in stable.items()}
    np.savez_compressed(OUT/'actions.npz',ids=ids,y=y,parent=parent,**stable)
    REPORT.write_text(json.dumps(dict(reference=59199611, arms=ARMS,results=reports,method=
        'Fit three independent whole-booking heads for the full feature roster, spending only, and registration '
        'plus berth and companions. Cross-fit their logits within each outer training set. At each observable '
        'cohort axis, estimate the variance of a calibration intercept and two relative head slopes from '
        'products of calibration score estimates in disjoint booking banks. Fit crossed Gaussian-shrunk '
        'effects with those estimated variances. Compare global calibration, a fixed prior, and ablations '
        'of cohort priors. Late booking labels train no arm. The final anchored policy transfers only '
        'the cohort increment, using a historic confidence archive for the released label. Repeated '
        'splits share the same local labels.'
    ),indent=2)+'\n')
    print(reports['repeated'],flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
