"""Check whether unlabeled model agreement can identify the zero-bill component before its outcome is known."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from audit_shared_failure_directions_n29 import test_consensus
from competing_manifest_triggers_n30 import OUT as TRIGGERS, decisions
from intersect_manifest_triggers_n30 import prior_votes
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from orthogonal_receipt_contrast_n30 import OUT, rules
from three_tied_releases_n30 import data


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y)
    bills=f[FEES]
    paid=bills.gt(0).any(axis=1).to_numpy()
    zero=~paid&bills.notna().all(axis=1).to_numpy()
    fixed=test_consensus(f,y,ids)
    _,six=opinion_panels(f,y,ids,folds,base,np.ones(len(ids),bool),paid)
    idx=pd.Index(ids)
    changes={}
    report={}
    for j,(tag,fold) in enumerate(folds.items()):
        p=base[tag]
        scores=np.full((len(ids),6),np.nan)
        for k in range(8):
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                q=idx.get_indexer(z['ids'])
                assert (q>=0).all()
                scores[q]=z['scores']
        direct=rules(scores,p,conf)['direct']&zero&p&same[tag]
        historical=np.r_[masks[tag]['hard'],fixed]
        prior=prior_votes(f,fold,tag,ids,y,p)
        trig=restore(TRIGGERS.name,tag,fold,ids,y,np.ones(len(ids),bool))
        four=np.column_stack([prior,decisions(trig,p,conf)['both_directions']])
        existing=~six[j].any(1)
        changes[tag]=dict(unfiltered=direct,historic=direct&historical,
                          six_quiet=direct&historical&existing,
                          ten_quiet=direct&historical&existing&~four.any(1))
    changes['repeat']={k:v&changes['ordered'][k]&(base['random']==base['ordered']) for k,v in changes['random'].items()}
    for tag,plans in changes.items():
        src='random' if tag=='repeat' else tag
        wrong=y!=base[src][:n]
        report[tag]={}
        for k,flag in plans.items():
            report[tag][k]={name:count(flag[:n],region,wrong) for name,region in
                            dict(all=masks[src]['all'],fresh=masks[src]['new_orders'],
                                 solo=masks[src]['all']&solo[:n],multi=masks[src]['all']&~solo[:n]).items()}
            report[tag][k]['test']=int(flag[n:].sum())
        print(tag,report[tag],flush=True)
    report['method']=('Restrict to known complete zeros where the parent says transported and the orthogonal '
                      'model predicts non-transport. In each validation independently require all historic strong '
                      'models to agree with the parent and, successively, all six older or six plus four newer '
                      'families to agree as well. Queries use two matched-size orthogonal fits but published full-fit '
                      'historical models; test gate counts are provisional. No true query outcome enters gating.')
    (ROOT/'reports/nov23_matched_learning_curve/verify_untouched_zero_receipt_scope_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
