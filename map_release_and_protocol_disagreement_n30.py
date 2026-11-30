"""Separate disagreements among scored files from disagreements caused only by local fold choice."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count
from four_tied_releases_n30 import aligned
from higher_order_manifest_likelihood_n30 import OUT as HISTORY
from learn_model_disputes_n30 import EXPERTS,OUT as DUELS,folds as predictions
from tabicl_pair_evidence_n30 import TAGS

OUT=ART/'nov30_release_and_protocol_disagreement'
REPORT=ROOT/'reports/nov23_matched_learning_curve/map_release_and_protocol_disagreement_n30.json'


def run():
    (f,y,_,ids,part,conf,base,masks,_,same),changes=aligned()
    n=len(y);g=f.PassengerId.str[:4].to_numpy();idx=pd.Index(ids)
    known=masks['random']['all'];later=masks['random']['new_orders']
    reference=base['random']^changes
    assert (reference[:n][known]==y[known]).sum()==7127
    p_equal=base['random']==base['ordered']
    actual_dispute=(~same['random'])&(~same['ordered'])&p_equal
    one_protocol=(same['random']!=same['ordered'])&p_equal
    shifts=~p_equal
    common=same['random']&same['ordered']&p_equal
    with np.load(ART/'nov30_complete_dissent_panel/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);quiet=z['scope512']
    assert not (quiet&~common).any()
    strata=dict(historical_quiet=quiet,other_common=common&~quiet,release_disagreement=actual_dispute,
                only_one_protocol=one_protocol,split_changed_reference=shifts)
    assert np.all(np.stack(list(strata.values())).sum(0)==1)
    assert actual_dispute[n:].sum()==26 and not (one_protocol|shifts)[n:].any()
    truth=y!=reference[:n]
    inventory={k:dict(local=int((v[:n]&known).sum()),errors=int((v[:n]&known&truth).sum()),test=int(v[n:].sum()))
               for k,v in strata.items()}
    signs=[];names=[*EXPERTS,'duels','deep_density','density_correction']
    for tag in TAGS:
        values=np.full((len(ids),len(names)),np.nan)
        for k,(q,s) in enumerate(predictions(tag,ids,y,g)):
            values[q,:len(EXPERTS)]=s
            with np.load(ART/'nov30_correct_simulated_manifest_density'/f'{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids[q])
                values[q,-1]=z['scores'].mean(0)[:,1]
        for offset,path,field,col in [(-3,DUELS,'scores',2),(-2,HISTORY,'scores',2)]:
            with np.load(path/f'{tag}.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
                values[:,offset]=z[field][:,col]
        assert np.isfinite(values).all()
        signs.append((values>=0)!=reference[:,None])
    signs=np.stack(signs)
    stable=signs.sum(0)>=2
    def measure(flag,area):
        return dict(all=count(flag[:n],area[:n]&known,truth),later=count(flag[:n],area[:n]&later,truth),
                    test=int((flag[n:]&area[n:]).sum()))
    decisions={name:stable[:,j] for j,name in enumerate(names)}
    decisions.update(majority_experts=stable.sum(1)>len(names)//2,all_experts=stable.all(1),
                     strong_tabular=stable[:,0]&stable[:,1]&stable[:,2])
    report=dict(inventory=inventory,results={k:{d:measure(v,area) for d,area in strata.items()} for k,v in decisions.items()},
                per_allocation={tag:{k:{d:measure(signs[j,:,kidx],area) for d,area in strata.items()}
                          for kidx,k in enumerate(names)} for j,tag in enumerate(TAGS)},
                method='Compare every challenger directly to the fourth scored 82.534% reference. Distinguish file disagreement '
                'within both validation protocols from an unstable baseline itself or disagreement in only one replay. These '
                'last two categories have no analogue in the released files. Reference files and challenger votes use no test labels.')
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=reference,votes=signs,names=np.array(names),
                        known=known,later=later,**strata)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(inventory,{s:(r['release_disagreement'],r['other_common']) for s,r in report['results'].items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
