"""Estimate shared log-odds residuals from different bookings with identical observable profiles."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from compare_common_error_twins_n30 import keys
from five_scored_releases_d01 import load
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices

REPORT = ROOT / 'reports/nov23_matched_learning_curve/repeated_profile_effects_d01.json'


def profile_shift(key, group, truth, train_probability, train, query):
    predicted = train_probability
    table = pd.DataFrame(dict(profile=key[train], group=group[train], residual=truth[train]-predicted,
                              curvature=predicted*(1-predicted)))
    # Average within a booking so siblings with the same profile get one independent vote.
    votes = table.groupby(['profile','group']).mean().reset_index()
    votes['rr'] = votes.residual**2
    votes['cc'] = votes.curvature**2
    totals = votes.groupby('profile')[['residual','curvature','rr','cc']].sum()
    # Distinct-booking products estimate between-profile variance on the log-odds scale.
    # A variance of zero retains the fitted baseline when repeated profiles add no signal.
    cov = np.square(totals.residual).sum() - totals.rr.sum()
    scale = np.square(totals.curvature).sum() - totals.cc.sum()
    variance = max(0.,cov/max(scale,1e-10))
    test = totals.reindex(key[query]).fillna(0)
    return ((variance*test.residual)/(1+variance*test.curvature)).to_numpy(), float(variance)


def opposite_witness(key, group, y):
    tab = pd.DataFrame(dict(key=key, group=group, y=y.astype(int)))
    by_key = tab.groupby('key').y
    own = tab.groupby(['key','group']).y
    pos = (by_key.transform('sum')-own.transform('sum')).to_numpy()
    others = (by_key.transform('size')-own.transform('size')).to_numpy()
    return others, np.where(y,others-pos,pos)


def run():
    ids,y,parent,known,later,_,hard = load()
    df = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids, df.PassengerId)
    with np.load(ART/'dec01_compare_new_error_coverage/aligned.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        remaining = hard & ~archive['stable'].any(1)
    n = len(y)
    fields = keys(df)
    group = df.PassengerId.str[:4].to_numpy()
    wrong = parent[:n] != y
    scopes = {'all':np.ones(len(ids),bool), 'remaining':remaining}
    witnesses = {}
    for key, codes in fields.items():
        others, opposite = opposite_witness(codes[:n],group[:n],y)
        witnesses[key] = {}
        for tag, area in scopes.items():
            sel = known & area[:n] & wrong
            witnesses[key][tag] = dict(errors=int(sel.sum()), no_identical_other_order=int((sel & (others==0)).sum()),
                         matches_only_same_outcome=int((sel & (others>0) & (opposite==0)).sum()),
                         opposing_outcome_another_order=int((sel & (opposite>0)).sum()))
    raw = np.column_stack(matrices(df))
    plans = []
    variances = {}
    partitions = {}
    indices = np.arange(len(ids))
    for tag in ('d01-repeat-52831','d01-repeat-71947','contiguous'):
        ranks = np.unique(group,return_inverse=True)[1]
        fold = np.minimum(4,5*ranks//(ranks.max()+1)) if tag=='contiguous' else allocation(group,tag,5)
        inner = allocation(group,tag+'inner',3)
        scores = np.full((len(ids),1+len(fields)),np.nan)
        variances[tag] = []
        for k in range(5):
            train = np.flatnonzero(fold[:n]!=k)
            query = indices[fold==k]
            assert not np.isin(group[train],group[query]).any()
            p = np.full(len(train),np.nan)
            for j in range(3):
                held = inner[train]==j
                donor = train[~held]
                boost_fit = boost().fit(raw[donor],y[donor])
                p[held] = boost_fit.predict_proba(raw[train[held]])[:,1]
            base = boost().fit(raw[train],y[train]).predict(raw[query],raw_score=True)
            scores[query,0] = base
            sigma = {}
            for col,(field,key) in enumerate(fields.items(),1):
                shift,sigma[field] = profile_shift(key,group,y,p,train,query)
                scores[query,col] = base + shift
            variances[tag].append(sigma)
        assert np.isfinite(scores).all()
        decisions = scores>=0
        partitions[tag] = dict(correct=(decisions[:n]==y[:,None]).sum(0).tolist(),
                               brier=np.square(expit(scores[:n])-y[:,None]).mean(0).tolist())
        plans.append((decisions[:,0,None]==parent[:,None]) & (decisions[:,1:]!=parent[:,None]))
    changes = np.stack(plans).sum(0)>=2
    achieved = {}
    for col,field in enumerate(fields):
        achieved[field] = {}
        for tag,m in scopes.items():
            a = changes[:,col] & m
            achieved[field][tag] = dict(**count(a[:n],known,wrong),test=int(a[n:].sum()))
    result = dict(witnesses=witnesses, partitions=partitions, empirical_variance=variances,
                  corrected_after_raw_parent_agreement=achieved, fields=['baseline',*fields],
                  interpretation='Witnesses use all training labels retrospectively. No duplicate does not imply '
                  'predictability. Predictions use distinct outer bookings and inner out-of-fold expected '
                  'probabilities to learn a shrunken residual for each exact profile. No names used.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(witnesses,achieved,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
