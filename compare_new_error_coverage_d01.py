"""Measure overlaps among the new proposals and test whether their matched controls can route objections."""
import json
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from five_scored_releases_d01 import load
from learn_model_disputes_n30 import held_calibration
from replicate_common_manifest_twins_n30 import allocations
from tabicl_pair_evidence_n30 import TAGS

OUT = ART/'dec01_compare_new_error_coverage'
REPORT = ROOT/'reports/nov23_matched_learning_curve/compare_new_error_coverage_d01.json'


def main():
    ids,y,b,known,later,same,hard = load()
    n = len(y)
    groups = np.array([v[:4] for v in ids])
    wrong = y != b[:n]
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        margin = a['conf']
    with np.load(ART/'dec01_booking_cabin_arrangements/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        cabin = a['raw']
    direction = np.where(b,-1,1)
    votes = []
    routes = []
    for s,tag in enumerate(TAGS):
        with np.load(ART/'dec01_conditional_probability_bounds'/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            bounds = logit(a['probabilities'].clip(.001,.999))
        with np.load(ART/'dec01_match_transport_within_receipts'/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            t = logit(a['pooled'])
            paid = logit(a['local'][:,1,3])
        signals = np.c_[t[:,4],paid,cabin[s,:,1],bounds[:,3]] * direction[:,None]
        controls = np.c_[t[:,3],t[:,0],cabin[s,:,2],bounds[:,1]] * direction[:,None]
        votes.append(signals>0)
        changes = np.zeros((len(ids),3),bool)
        seen = np.zeros(len(ids),int)
        # Within each genuine outer holdout train only on its other held-out
        # bookings. These passengers were also withheld from the underlying fits.
        for outer,q in allocations(tag,ids,y,groups):
            local = q[q<n]
            for tix,h in held_calibration(local,groups[q],n,40481):
                train = q[tix]
                train = train[known[train]]
                ask = q[h]
                seen[ask] += 1
                for j,mat in enumerate((np.c_[b,margin,signals], np.c_[b,margin,signals,signals-controls],
                                      np.c_[b,margin,signals,signals-controls,(signals>0)&(controls<=0)])):
                    model = LogisticRegression(C=.25,max_iter=350).fit(mat[train],wrong[train])
                    changes[ask,j] = (model.predict_proba(mat[ask])[:,1]>.5) & (signals[ask]>0).any(1)
        assert (seen==1).all()
        routes.append(changes)
    stable = np.stack(votes).sum(0)>=2
    with np.load(ART/'dec01_independent_receipt_components/aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        np.testing.assert_array_equal(a['reference'],b)
        # This family's third split is different. Its repeated action can be
        # inventoried, but does not enter the matched-fold calibrations above.
        stable = np.column_stack((stable,a['2_components']))
    names = ['transport','basket_transport','cabin_layout','response_limits','receipt_components']
    areas = dict(all=np.ones(len(ids),bool),five=same,shared=hard)
    def stats(mask):
        return {k:dict(all=count(mask[:n],area[:n]&known,wrong),later=count(mask[:n],area[:n]&later,wrong),
                       test=int((area[n:]&mask[n:]).sum())) for k,area in areas.items()}
    degree = stable.sum(1)
    sources = {name:dict(any=stats(stable[:,j]),exclusive=stats(stable[:,j] & (degree==1))) for j,name in enumerate(names)}
    intersections = {a+'+'+c:stats(stable[:,names.index(a)]&stable[:,names.index(c)]) for a,c in combinations(names,2)}
    routers = np.stack(routes).sum(0)>=2
    result = dict(sources=sources,intersections=intersections,at_least={str(k):stats(degree>=k) for k in range(1,6)},
                  untouched={k:dict(errors=int((known & wrong & z[:n] & (degree[:n]==0)).sum()),
                                    correct=int((known & ~wrong & z[:n] & (degree[:n]==0)).sum()),
                                    test=int((z[n:]&(degree[n:]==0)).sum())) for k,z in areas.items()},
                  routed={k:stats(routers[:,i]) for i,k in enumerate(('actual_only','with_controls','with_crossings'))},
                  method='Each source needs two training allocations to object to the fifth file. Source-exclusive '
                  'counts are passenger-level set differences. The two transport methods are related. The router '
                  'uses only the four sources sharing exact outer training folds; source-vs-control differences '
                  'are calibrated on separate bookings within those holdouts. Historical leaders were selected '
                  'using the same local labels. Test numbers describe proposal coverage only.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=b,names=np.array(names),stable=stable,routes=np.stack(routes))
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print('shared',[(k,v['shared']['all']) for k,v in result['at_least'].items()],result['untouched']['shared'])
    print('routed',result['routed'])


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
