"""Compare paired candidate gains under observed test composition and check missing validation support."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, data
from archive_domain_shift_n26 import propensity, raw_features
from conditional_challenger_confidence_n29 import load_scores
from successive_charge_subsets_n29 import flags


def poststratify(cells, source, test):
    n_cells = int(cells.max())+1
    ns = np.bincount(cells[source], minlength=n_cells)
    nt = np.bincount(cells[test], minlength=n_cells)
    covered = ns > 0
    w_cell = np.divide(nt,ns,out=np.zeros(n_cells),where=covered)
    return w_cell[cells[source]], int(nt[~covered].sum())


def run():
    frame,y,groups,ids,folds,conf,bases,masks,_ = data()
    n = len(y)
    test = np.arange(n,len(ids))
    group = frame.PassengerId.str[:4]
    size = group.map(group.value_counts()).to_numpy()
    # These raw strata remain observable on all validation and test passengers.
    cells = pd.DataFrame({'size':np.minimum(size,3),'origin':frame.HomePlanet.fillna('?'),
                          'sleep':frame.CryoSleep.astype('string').fillna('?'),
                          'paying':frame[FEES].gt(0).any(axis=1)}).groupby(['size','origin','sleep','paying']).ngroup().to_numpy()
    domain = np.arange(len(frame)) >= n
    group_ids=group.to_numpy()
    assert not np.isin(group_ids[:n],group_ids[test]).any()
    ratio,clf = propensity(raw_features(frame),domain,group_ids)
    report={'domain_classifier':clf,'test_size':len(test),'modes':{}}
    for tag in folds:
        def read(folder):
            return load_scores(folder,tag,ids,y)
        base=bases[tag]
        rr=read('successive_charge_subsets')
        inc=flags(rr,base,conf)['amount_refinement']
        dossier=read('latent_travel_profile_trees')
        mix=(dossier[:,1,2]>dossier[:,0,2])!=base
        pair=(read('paired_total_supervision')[:,2]>=0)!=base
        votes=load_scores('corroborate_tilt_pair_rank',tag,ids,y,'_primary')
        candidates={'amount_refinement':inc,'latent_tree':mix,'pair_counts':pair,'three_models':votes}
        output={}
        for population in ['all','new_orders']:
            selection=np.flatnonzero(masks[tag][population])
            w,missing=poststratify(cells,selection,test)
            positive=w>0
            odds=ratio[selection]
            row={'labeled_rows':len(selection),'unsupported_test_rows':missing,
                 'weighted_effective_n':float(w.sum()**2/(w@w)),
                 'validation_size_1_2_3plus':np.bincount(np.minimum(size[selection],3),minlength=4)[1:].tolist(),
                 'test_size_1_2_3plus':np.bincount(np.minimum(size[test],3),minlength=4)[1:].tolist(),'candidates':{}}
            for name,changes in candidates.items():
                delta=changes[selection]*np.where(base[selection]!=y[selection],1,-1)
                row['candidates'][name]=dict(ordinary_pp=100*float(delta.mean()),
                    same_mix_on_supported_pp=100*float(np.average(delta[positive],weights=w[positive])),
                    odds_weighted_pp=100*float(np.average(delta,weights=odds)) if population=='all' else None,
                    observed_test_changes=int(changes[test].sum()),
                    expected_changes_on_supported=float(w@changes[selection]))
            output[population]=row
        report['modes'][tag]=output
        print(tag, [(k,v['unsupported_test_rows'],[(a,round(b['same_mix_on_supported_pp'],3)) for a,b in v['candidates'].items()]) for k,v in output.items()],flush=True)
    print('domain auc',clf['auc'],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/reweight_current_challengers.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
