"""Test whether a risk ranking can locate the common mistakes even when automatic flips lose accuracy."""
import json

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from age_hazard_evidence_n29 import ART,ROOT
from compare_new_error_coverage_d01 import OUT as COVERAGE
from condition_on_scored_decisions_d01 import OUT as CONDITIONAL
from five_scored_releases_d01 import load
from tabicl_pair_evidence_n30 import TAGS

REPORT = ROOT/'reports/nov23_matched_learning_curve/rank_unresolved_manifest_errors_d01.json'


def describe(risk, area, known, later, wrong):
    n=len(wrong)
    groups={}
    for name,split in [('all',known),('later',later)]:
        use=area[:n]&split
        score=risk[:n][use]
        y=wrong[use]
        groups[name]=dict(labelled=int(len(y)),errors=int(y.sum()),
                          auc=float(roc_auc_score(y,score)),average_precision=float(average_precision_score(y,score)))
    # Define the operating points using only the unknown-label test population.
    for fraction in (.05,.10,.20):
        target=risk[n:][area[n:]]
        threshold=np.quantile(target,1-fraction)
        pick=area & (risk>=threshold)
        row=dict(cutoff=float(threshold),test=int(pick[n:].sum()))
        for name,split in [('all',known),('later',later)]:
            observed=pick[:n]&split
            total=int(observed.sum())
            correct=int((observed&wrong).sum())
            available=int((wrong&area[:n]&split).sum())
            row[name]=dict(selected=total,errors=correct,correct_predictions=total-correct,
                           precision=correct/total if total else None,recall=correct/available)
        groups[str(fraction)]=row
    return groups


def main():
    ids,y,b,known,later,five,hard=load()
    n=len(y)
    with np.load(COVERAGE/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        remaining=hard & ~a['stable'].any(1)
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'],ids)
        proxy=-a['conf']
    opinions=[]
    for tag in TAGS:
        with np.load(CONDITIONAL/f'{tag}.npz') as a:
            np.testing.assert_array_equal(a['ids'],ids)
            p=a['probabilities']
        opinions.append(np.where(b[:,None],1-p,p))
    score=np.median(opinions,axis=0)
    methods=dict(proxy_uncertainty=proxy,direct_error=score[:,1],joint_outcomes=score[:,2],
                 decision_likelihood=score[:,3],mean_conditional=score[:,1:].mean(1))
    scopes=dict(all=np.ones(len(ids),bool),five_agree=five,shared=hard,still_shared=remaining)
    result={k:{r:describe(v,m,known,later,y!=b[:n]) for r,m in scopes.items()} for k,v in methods.items()}
    result['method']='Operating points are quantiles of unlabelled official test risk in each region. Inspect five, '
    result['method']+='ten and twenty percent review budgets. All three learned risks used earlier-labelled bookings '
    result['method']+='only, excluding the query booking at each outer fit. Later labels are held out for these models. '
    result['method']+='Reliable ranking can concentrate errors even when most selected original predictions are correct.'
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print({k:(t['still_shared']['all'],t['still_shared']['0.1']) for k,t in result.items() if k!='method'},flush=True)


if __name__=='__main__':
    main()
