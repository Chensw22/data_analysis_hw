"""Identify the same corrected and harmed passengers when model objections replicate across splits."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from adjudicate_tied_release_objections_n29 import evidence
from age_hazard_evidence_n29 import ART, FEES, ROOT
from tied_cabin_age_releases_n29 import data


def run():
    f,y,g,ids,folds,conf,b,masks,solo,same=data()
    n=len(y)
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    ballots={tag:evidence(tag,b[tag],ids,y,conf,paid,solo)[0][:n] for tag in folds}
    shared=(b['random'][:n]==b['ordered'][:n]) & same['random'][:n] & same['ordered'][:n]
    wrong=b['random'][:n]!=y
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        core=z['shared_solo']
    populations=dict(evaluable=shared&masks['random']['all']&masks['ordered']['all'],
                     hard=shared&masks['random']['hard']&masks['ordered']['hard'],
                     recurring_solo=shared&core)
    stable=ballots['random'] & ballots['ordered']
    rules=dict(any_objection_either=(ballots['random']|ballots['ordered']).any(1),
               objection_in_both=ballots['random'].any(1)&ballots['ordered'].any(1),
               same_source=stable.any(1),two_repeated_sources=stable.sum(1)>=2)
    for j,k in enumerate(['shared_view_failure','residual_receipt','cabin_receipt','age']):
        rules[k]=stable[:,j]
    result={}
    for name,population in populations.items():
        row={'people':int(population.sum()),'errors':int((wrong&population).sum()),'objections':{}}
        for code,flag in rules.items():
            use=flag&population
            row['objections'][code]=dict(corrected=int((use&wrong).sum()),harmed=int((use&~wrong).sum()))
        result[name]=row
        print(name,row,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/repeatability_of_new_objections.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
