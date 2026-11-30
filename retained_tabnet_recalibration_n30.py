"""Repeat only the historical TabNet threshold estimation on four new booking partitions."""
import json

import numpy as np
from booking_mix_confidence_transfer_n26 import partition
from freeze_retained_tabnet_n30 import ART,ROOT,PARENT,calibrate,source
from repeated_archive_misses_n26 import count
from three_tied_releases_n30 import data
from verify_missing_age_distribution_n29 import edit as age_edit

REPORT=ROOT/'reports/nov23_matched_learning_curve/retained_tabnet_recalibration_n30.json'
SEEDS=(30043,30319,30613,30941)


def run():
    f,y,g,ids,folds,conf,b,masks,_,consensus=data()
    n=len(y);outer=folds['random'];known=masks['random']['all']
    with np.load(ART/'nov27_dissent_likelihood_transfer/aligned.npz') as z:
        np.testing.assert_array_equal(z['passenger'],ids);base=z['first']
    with np.load(ART/'nov27_outsider_directional/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        old=z['parent'];risk=np.where(base,1-z['tabnet'].mean(1),z['tabnet'].mean(1))
        flags={s:z['TabNet_retained_'+s] for s in folds}
    with np.load(ART/'nov29_marginalize_missing_registration/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        age_flips={s:age_edit(z[s],z['missing'],ref) for s,ref in b.items()}
    age={s:b[s]^v for s,v in age_flips.items()}
    # The third rule was applied only where cabin and age agree by construction.
    route={s:b[s]^((~consensus[s])&(~age_flips[s])) for s in b}
    _,official,_=source(PARENT,f.iloc[n:])
    check=json.loads((ROOT/'reports'/PARENT/'selection.json').read_text())
    with np.load(ART/PARENT/'inputs.npz') as zz:minimum=int(zz['minimum'])
    historical=check['results'][str(minimum)]['all']
    for s in b:
        np.testing.assert_array_equal(route[s][n:],official)
        assert np.array_equal((age[s]==b[s])&(route[s]==b[s]),consensus[s])
    changed=(route['random']!=b['random'])[:n]
    assert count(changed,np.ones(n,bool),b['random'][:n]!=y)==historical
    for seed in SEEDS:
        side=partition(g,'retained_tabnet_replication_'+str(seed),4)
        fl=np.zeros(len(ids),bool)
        for k in range(8):
            for j in range(4):
                t=np.flatnonzero(known&(outer==k)&(side!=j));q=np.flatnonzero((outer==k)&(side==j))
                assert not np.isin(g[t],g[q]).any()
                cuts=calibrate(risk,base,y,t,1.)
                fl[q]=(base[q]==old[q])&(risk[q]>=cuts[base[q].astype(int)])
        fl[n:]=flags['random'][n:]
        flags[str(seed)]=fl
    report={};edits={}
    for k,v in flags.items():
        s='ordered' if k=='ordered' else 'random'
        act=v&(old==b[s])&consensus[s];edits[k]=act
        output=route[s]^act
        compare={}
        for label,parent in [('third_route',route[s]),('second_age',age[s]),('first_cabin',b[s])]:
            fl=(parent!=output)[:n];bad=parent[:n]!=y
            compare[label]=dict(all=count(fl,known,bad),hard=count(fl,known&masks[s]['hard']&consensus[s][:n],bad),
                                new=count(fl,known&masks[s]['new_orders'],bad),test=int((parent[n:]!=output[n:]).sum()))
        report[k]=compare
    summary={'validation':'Additional splits refit supervised TabNet thresholds in each frozen outer fold; they reuse the raw base neural model and the same passenger labels. Third release receives only changes on all-three agreement.', 'validation_by_seed':report,
        'random_and_ordered_same_test_mask':bool(np.array_equal(edits['random'][n:],edits['ordered'][n:])),
        'random_and_ordered_disagree_train':int(((edits['random'][:n]!=edits['ordered'][:n])&known).sum())}
    REPORT.write_text(json.dumps(summary,indent=2)+'\n')
    print([(k,r['third_route']['all'],r['second_age']['all'],r['first_cabin']['all']) for k,r in report.items()],summary['random_and_ordered_disagree_train'],flush=True)


if __name__=='__main__':run()
