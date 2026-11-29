"""Measure overlap and yield of screening the same solo profiles by independent risk rankings."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT
from coupled_service_champion_n29 import data


def run():
    frame,y,groups,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    bags={}
    for name in ('nested_solo_error_pairs','neural_consensus_error_target'):
        with np.load(ART/('nov29_'+name)/'aligned.npz') as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['y'],y)
            if 'shared_solo' in z:
                eligible=z['shared_solo']
            bags[name]={s:z[s][:n] for s in folds}
    wrong=base['random'][:n]!=y
    assert eligible.sum()==3007 and (eligible&wrong).sum()==277
    report={}
    for fraction in (.01,.05,.1):
        across={}
        result={}
        for tag,fold in folds.items():
            score=np.c_[bags['nested_solo_error_pairs'][tag][:,0],
                        bags['neural_consensus_error_target'][tag][:,0],
                        bags['neural_consensus_error_target'][tag][:,1]]
            ranks=np.zeros_like(score)
            for k in range(8):
                h=np.flatnonzero(eligible & (fold==k))
                for j,col in enumerate(score.T):
                    sequence=np.argsort(-col[h],kind='stable')
                    ranks[h[sequence],j]=(np.arange(len(h))+.5)/len(h)
            votes=ranks<=fraction
            rules=dict(confidence=votes[:,0],either_neural=votes[:,1:].any(1),all_three=votes.all(1),
                       majority=votes.sum(1)>=2,average_rank=ranks.mean(1)<=fraction)
            across[tag]={s:eligible & sel for s,sel in rules.items()}
            result[tag]={s:dict(reviews=int(sel.sum()),errors=int((sel&wrong).sum())) for s,sel in across[tag].items()}
        result['same_passengers']={}
        for s in across['random']:
            common=across['random'][s]&across['ordered'][s]
            union=across['random'][s]|across['ordered'][s]
            result['same_passengers'][s]=dict(in_both=int(common.sum()),errors_in_both=int((common&wrong).sum()),
                                              errors_in_either=int((union&wrong).sum()))
        report[str(fraction)]=result
    # Descriptive rates retain every correct passenger who meets the same criteria.
    deck=frame.iloc[:n].Cabin.str[0].fillna('?')
    origin=frame.iloc[:n].HomePlanet.fillna('?')
    incidence={}
    for field,values in [('deck',deck),('origin',origin)]:
        cells={}
        for value in sorted(values.unique()):
            for label in (False,True):
                m=eligible & (values.to_numpy()==value) & (base['random'][:n]==label)
                cells[f'{value}_{label}']=dict(passengers=int(m.sum()),errors=int((m&wrong).sum()))
        incidence[field]=cells
    summary=dict(rankings=report,incidence=incidence)
    (ROOT/'reports/nov23_matched_learning_curve/solo_review_overlap.json').write_text(json.dumps(summary,indent=2)+'\n')
    for r,v in report.items():
        print(r,v['random']['all_three'],v['ordered']['all_three'],v['same_passengers']['all_three'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
