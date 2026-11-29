"""Partition incumbent errors by model dissent, neighborhood risk and observable passenger conditions."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, data
from conditional_challenger_confidence_n29 import load_scores


def run():
    f,y,g,ids,folds,conf,parent,scopes,solo = data()
    n = len(y)
    complete = f[['Cabin','CryoSleep','Age','HomePlanet','Destination','VIP',*FEES]].notna().all(axis=1).to_numpy()[:n]
    paid = f[FEES].gt(0).any(axis=1).to_numpy()[:n]
    sleep = f.CryoSleep.eq(True).to_numpy()[:n]
    awake = f.CryoSleep.eq(False).to_numpy()[:n]
    result = {}
    for tag in folds:
        def read(key,suffix=''):
            return load_scores(key,tag,ids,y,suffix)[:n]
        b = parent[tag][:n]
        pop = scopes[tag]['hard']
        earlier = read('corroborate_tilt_pair_rank','_votes').any(1)
        mixture = read('latent_travel_profile_trees')
        receipt = read('successive_charge_subsets')
        opposition = np.column_stack([(mixture[:,1,2]>mixture[:,0,2])!=b,
                                      (receipt[:,0]+receipt[:,2::2].sum(1)>=0)!=b])
        later = opposition.any(1)
        classes = {'prior_three_object':earlier,'only_new_views':~earlier & later,'all_five_agree':~earlier & ~later}
        assert np.all(np.column_stack(list(classes.values())).sum(1)==1)
        subgroups = {'entire':np.ones(n,bool),'solo':solo[:n],'complete':complete,'sleep_without_positive':sleep & ~paid,
                     'awake_with_positive':awake & paid,'other_sleep_spending':~((sleep & ~paid)|(awake & paid))}
        wrong = b != y
        risk = read('matched_error_neighborhoods')[:,2].mean(1)
        stats = {}
        for label, membership in classes.items():
            rows = {}
            for category,mask in subgroups.items():
                select = pop & membership & mask
                rows[category] = dict(errors=int((select & wrong).sum()),correct=int((select & ~wrong).sum()),
                                      errors_above_half_risk=int((select & wrong & (risk>.5)).sum()),
                                      correct_above_half_risk=int((select & ~wrong & (risk>.5)).sum()))
            stats[label] = rows
        assert sum(item['entire']['errors'] for item in stats.values()) == int((pop & wrong).sum())
        result[tag] = stats
        print(tag, [(name, entry['entire']) for name,entry in stats.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/retained_error_profiles.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
