"""Require an archived classifier to independently oppose high-risk decisions on the broad unresolved population."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from joint_booking_interactions_n30 import OUT as BOOKING
from three_tied_releases_n30 import data


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data()
    n=len(y)
    with np.load(ART/'nov26_latent_passenger_difficulty/panel.npz') as z:
        for field,expected in [('passenger',ids),('fold',folds['random']),('y',y)]:
            np.testing.assert_array_equal(z[field],expected)
        names=z['names'].tolist()
        assert names[-3:]==['Mitra','TabICL fare','Nori fare']
        scores=z['scores']
    with np.load(ART/'nov27_broad_population_expert_crosscheck/unanimous_party_actions.npz') as z:
        np.testing.assert_array_equal(z['opinions'][:,1:4]>=.5, scores[:,-3:]>=.5)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind=z['blind']
    wrong=base['random'][:n]!=y
    proposals={};report={}
    for tag,fold in folds.items():
        with np.load(ART/'nov30_subthreshold_receipt_and_booking_risk'/(tag+'.npz')) as z:
            np.testing.assert_array_equal(z['fold'],fold);np.testing.assert_array_equal(z['ids'],ids)
            risk=z['risks'][:,0]
        b=base[tag];opposed=(scores>=.5)!=b[:,None]
        classic=opposed[:,:-3].sum(1);foundation=opposed[:,-3:].sum(1)
        dissent=dict(any=opposed.any(1),two_classic=classic>=2,any_foundation=foundation>0,
            both_families=(classic>0)&(foundation>0),two_foundations=foundation>=2)
        metrics={};record={}
        for quantile in [.0,.80,.95]:
            use=blind.copy()
            for direction in (False,True):
                local=blind[:n]&(b[:n]==direction)
                # No validation outcomes enter the quantile. Separate directions
                # and split protocols have different predicted error distributions.
                use[b==direction] &= risk[b==direction]>=np.quantile(risk[:n][local],quantile)
            for key,mask in dissent.items():
                name=f'{int(100*(1-quantile)+.5)}pct_{key}'
                flag=use&mask
                metrics[name]=dict(all=count(flag[:n],masks[tag]['all'],b[:n]!=y),
                    new_orders=count(flag[:n],masks[tag]['new_orders'],b[:n]!=y),test=int(flag[n:].sum()))
                record[name]=flag
        report[tag]=metrics;proposals[tag]=record
    repeated={}
    for name,a in proposals['random'].items():
        b=proposals['ordered'][name]
        flag=a&b
        repeated[name]=dict(all=count(flag[:n],blind[:n],wrong),
            new_orders=count(flag[:n],masks['random']['new_orders'],wrong),test=int(flag[n:].sum()),
            order_count=int(np.unique(g[flag[:n]]).size))
    report['repeated']=repeated
    report['design']='On the fixed six-method blind population, screen the top 5%, 20%, or all confidence-model error risks within each predicted class. Then require an opposing vote from the frozen panel of 18 architectural families and three pretrained tabular models. Two order splits refit the risk calibration. The underlying archived probabilities have the same original out-of-booking fits in both. Repeated counts deduplicate passengers.'
    report['control']='The three foundation models reproduce columns 1 through 3 of the seven historical model votes exactly. Their zero objections are a construction check. Only the other 18 archived family means can add opposition here.'
    print(repeated,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/ranked_risk_archive_objections_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
