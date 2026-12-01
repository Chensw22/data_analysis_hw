"""Compare locally constant and locally linear residuals for complete passenger manifests."""
import json

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.special import expit, logit
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from scored_missing_receipts_d01 import load


OUT = ART / 'dec01_estimate_local_receipt_slopes'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/estimate_local_receipt_slopes_d01.json'
TAGS = ('slopes-47041', 'slopes-51031', 'contiguous')
COLUMNS = ('pilot', 'constant_24', 'slope_24', 'constant_64', 'slope_64')


def fields(frame):
    berth = frame.Cabin.str.split('/', expand=True)
    groups = frame.PassengerId.str[:4]
    bills = frame[FEES].to_numpy(float)
    bills = np.nan_to_num(bills)
    total = bills.sum(1)
    retail = bills[:, [1, 2]].sum(1)
    mix = (retail > 0).astype(int) + 2 * (total > retail)
    purchases = (bills > 0) @ (1 << np.arange(bills.shape[1]))
    focal = np.column_stack([
        frame.Age.to_numpy(), pd.to_numeric(berth[1]).to_numpy(), np.log1p(total),
        retail / np.maximum(total, 1), bills.max(1) / np.maximum(total, 1),
        groups.map(groups.value_counts()).to_numpy(),
    ])
    registration = pd.get_dummies(pd.DataFrame(dict(
        home=frame.HomePlanet, destination=frame.Destination, deck=berth[0],
        side=berth[2], sleep=frame.CryoSleep.astype('string'), vip=frame.VIP.astype('string'),
    )).astype('string'), dtype=float).to_numpy()
    geometry = np.c_[registration, np.log1p(bills), np.nan_to_num(focal)]
    return groups.to_numpy(), focal, geometry, mix, purchases


def distinct_neighbor_positions(distance, order_codes, limit):
    position = np.argsort(distance, kind='stable')
    _, unique = np.unique(order_codes[position], return_index=True)
    return position[np.sort(unique)[:limit]]


def local_update(delta, residual, variance, distances):
    """Estimate a shrunken logistic intercept with and without local slopes."""
    weights = np.exp(-2 * distances / max(float(distances[-1]), .10))
    wv = weights * variance
    numerator = np.dot(weights, residual)
    information = wv.sum()
    intercept = numerator / (information + 2.)
    # This is one penalized Newton step around the same fixed pilot probabilities.
    # The query is at the origin. Its score shift is the fitted local intercept.
    design = np.c_[np.ones(len(delta)), delta]
    penalty = np.diag(np.r_[2., np.repeat(3., delta.shape[1])])
    system = design.T @ (wv[:, None] * design) + penalty
    coef = np.linalg.solve(system, design.T @ (weights * residual))
    return intercept, coef[0]


def fit_fold(model_x, geom, focal, mix, purchases, groups, y, train, query):
    prediction = []
    assert not np.isin(groups[train], groups[query]).any()
    for learn, bank in GroupKFold(n_splits=2, shuffle=True, random_state=44029).split(train, groups=groups[train]):
        learn, bank = train[learn], train[bank]
        assert not np.isin(groups[learn], groups[bank]).any()
        model = boost().fit(model_x[learn], y[learn])
        bank_probability = model.predict_proba(model_x[bank])[:,1]
        base = model.predict_proba(model_x[query])[:,1]
        base_logit = logit(base.clip(.001, .999))
        residual = y[bank] - bank_probability
        variance = bank_probability * (1 - bank_probability)
        standardized = geom / np.maximum(geom[learn].std(0), .35)
        continuous = focal / np.maximum(focal[learn].std(0), .15)
        bank_order = groups[bank]
        output = np.zeros((len(query), 5))
        output[:,0] = base_logit
        for category in np.unique(mix[query]):
            donor = np.flatnonzero(mix[bank] == category)
            asked = np.flatnonzero(mix[query] == category)
            rows = query[asked]
            distance = cdist(standardized[rows], standardized[bank[donor]], 'sqeuclidean')
            distance /= standardized.shape[1]
            # The surrounding receipt geometry also distinguishes which services were used.
            distance += .15 * (purchases[rows,None] != purchases[bank[donor]])
            for j, ask in enumerate(asked):
                order = distinct_neighbor_positions(distance[j], bank_order[donor], 64)
                if len(order) < 12:
                    output[ask,1:] = base_logit[ask]
                    continue
                for k, limit in enumerate((24,64)):
                    pos = order[:limit]
                    peer = donor[pos]
                    delta = (continuous[bank[peer]] - continuous[query[ask]]).clip(-4,4)
                    updates = local_update(delta, residual[peer], variance[peer], distance[j,pos])
                    output[ask,1+2*k:3+2*k] = base_logit[ask] + np.clip(updates,-2.,2.)
        prediction.append(output)
    return np.mean(prediction,axis=0)


def run():
    ids,y,parent,known,later,same,quiet,_ = load()
    n = len(y)
    train_frame = pd.read_csv(ROOT / 'data/raw/train.csv')
    test_frame = pd.read_csv(ROOT / 'data/raw/test.csv')
    frame = pd.concat([train_frame,test_frame],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    complete = frame.drop(columns=['Name','Transported']).notna().all(axis=1).to_numpy()
    groups,focal,geometry,mix,purchases = fields(frame)
    model_x = np.column_stack(matrices(frame))
    wrong = parent[:n] != y
    learnable = known & ~np.isin(groups[:n], np.unique(groups[:n][later])) & complete[:n]
    scopes = dict(all=known, shared=known&same[:n], persistent=known&quiet[:n], late=later,
                  no_spend=known&(mix[:n]==0), mixed_receipt=known&(mix[:n]==3))
    results, votes = {}, []
    def stats(flag):
        return {name:count(flag[:n],area,wrong) for name,area in scopes.items()} | {'test':int(flag[n:].sum())}
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        if tag == 'contiguous':
            order_rank = np.unique(groups,return_inverse=True)[1]
            fold = 4*order_rank//(order_rank.max()+1)
        else:
            fold = allocation(groups,tag,4)
        scores = np.zeros((len(ids),len(COLUMNS)))
        for k in range(4):
            train = np.flatnonzero(learnable & (fold[:n]!=k))
            query = np.flatnonzero(complete & (fold==k))
            scores[query] = fit_fold(model_x,geometry,focal,mix,purchases,groups,y,train,query)
        pilot,short,affine,wide,affine_wide = ((scores>=0)!=parent[:,None]).T&complete
        policies = dict(slope24=affine, slope64=affine_wide,
                        slope_added24=affine&~short&~pilot, slope_added64=affine_wide&~wide&~pilot,
                        both_slopes_added=affine&affine_wide&~wide&~short&~pilot)
        votes.append(policies)
        assessed = known & complete[:n]
        metrics = dict(correct=int((~wrong & assessed).sum()))
        arm_metrics = {k:dict(accuracy=float(np.mean((scores[:n, j][assessed]>=0)==y[assessed])),
                              logloss=float(log_loss(y[assessed],expit(scores[:n,j][assessed]))))
                       for j,k in enumerate(COLUMNS)}
        results[tag] = dict(metrics=arm_metrics, parent=metrics, policies={k:stats(v) for k,v in policies.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,complete=complete,fold=fold,scores=scores,**policies)
        print(tag, {k:results[tag]['policies'][k] for k in ('slope_added24','slope_added64','both_slopes_added')}, flush=True)
    repeated = {k:stats(np.stack([m[k] for m in votes]).sum(0)>=2) for k in votes[0]}
    report = dict(reference=59199611, complete_population=stats(complete), results=results, repeated=repeated,
                  method='Fit the same boosting pilot on two complementary halves of earlier training bookings. '
                         'Collect honest residuals on disjoint donor bookings. Match 24 or 64 independent '
                         'donor orders by observed passenger fields and broad spending type. Evaluate whether '
                         'age, room position, party size, and receipt amounts or composition should contribute '
                         'locally varying slopes during the residual update. Compare to locally constant updates '
                         'with identical donor sets, weights, and intercept penalty. The reported rules only '
                         'change complete records. No late booking is used for fitting.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print('repeated',repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
