"""Test whether two architectures independently support a field-interaction correction."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from crossfit_pairwise_manifest_evidence_n30 import OUT as BOOST
from tabicl_pair_evidence_n30 import OUT as NEURAL,TAGS

OUT=ART/'nov30_compare_transformer_and_boosted_pairs'
REPORT=ROOT/'reports/nov23_matched_learning_curve/compare_transformer_and_boosted_pairs_n30.json'


def run():
    with np.load(NEURAL/'reference.npz') as ref:
        ids=ref['ids'];y=ref['y'];b=ref['incumbent'];agree=ref['eligible'];conf=ref['conf']
        masks={k:ref[k] for k in ['all','later','persistent']}
    with np.load(ART/'nov30_complete_dissent_panel/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        scope=z['scope512']
        np.testing.assert_array_equal(scope[:len(y)],masks['persistent'])
    idx=pd.Index(ids);n=len(y);direction=np.where(b,-1.,1.)
    decisions={}
    for tag in TAGS:
        evidence=np.full((len(ids),5),np.nan)
        for k in range(8):
            with np.load(NEURAL/f'pred_{tag}_{k}.npz') as a,np.load(BOOST/f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(a['ids'],z['ids'])
                q=idx.get_indexer(a['ids']);assert (q>=0).all() and np.isnan(evidence[q]).all()
                evidence[q]=np.c_[logit(a['scores'].clip(.001,.999)), z['scores']]
        assert np.isfinite(evidence).all()
        nr,nx,bt,pair,bx=(evidence*direction[:,None]).T
        any_cross=((nr<=0)&(nx>0))|((bt<=0)&(bx>0))
        neural_lift=nx-nr;boost_lift=bx-bt
        support=(nx>0)&(bx>0)
        rules=dict(both=support,both_improve=support&(neural_lift>0)&(boost_lift>0),
                   reverse_on_one=support&any_cross,reverse_on_both=support&(nr<=0)&(bt<=0),
                   exceeds_parent=support&(neural_lift+boost_lift>2*conf)&(neural_lift>0)&(boost_lift>0),
                   pairs_also=support&any_cross&(pair>0))
        decisions[tag]={key:v&agree for key,v in rules.items()}
    original=list(decisions.values())
    decisions['majority']={k:np.stack([v[k] for v in original]).sum(0)>=2 for k in original[0]}
    def score(v):
        wrong=y!=b[:n]
        return dict(**{k:count(v[:n],m,wrong) for k,m in masks.items()},test=int(v[n:].sum()),
                    test_in_scope=int((v[n:]&scope[n:]).sum()))
    report={tag:{key:score(v) for key,v in plans.items()} for tag,plans in decisions.items()}
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,scope=scope,eligible=agree,
                        **{k:np.stack([v[k] for v in original]) for k in original[0]})
    report['method']='For every held booking compare the raw and augmented arms of TabICL and boosting. All gates compare within-architecture changes and require both enriched models to disagree with the common parent. Majority requires the entire rule to recur on at least two outer splits. Global and historical-error populations are both evaluated.'
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
