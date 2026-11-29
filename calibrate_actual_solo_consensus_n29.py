"""Calibrate the neural and paired-profile error forecasts against the scored incumbent's own decisions."""
import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from complementary_error_coverage_n29 import load
from coupled_service_champion_n29 import data
from neural_consensus_error_target_n29 import OUT


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    paid=frame[FEES].gt(0).any(axis=1).to_numpy()
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        common=z['shared_solo']
    results={}
    for tag,fold in folds.items():
        b=base[tag]
        other='ordered' if tag=='random' else 'random'
        cross=load('paired_training_perturbations',other,ids,y)
        score=np.zeros((len(ids),3))
        mass=np.zeros(len(ids),int)
        for k in range(8):
            with np.load(OUT/f'{tag}_{k}.npz') as z:
                q=z['q']
                np.testing.assert_array_equal(z['ids'],ids[q])
                p=z['estimates']
                # Translate both predictions directly to the incumbent's probability of error.
                risk=logit(np.where(z['baseline'][:,None]==b[q,None],p,1-p).clip(.001,.999))
            confidence=conf[q].clip(0,5)
            ordinary=logit(cross[q,k,:].clip(.003,.997))*np.where(b[q],-1,1)[:,None]
            context=np.c_[confidence,b[q],paid[q],b[q]*paid[q],ordinary]
            designs=[context,np.c_[context,risk[:,0]],np.c_[context,risk,risk*paid[q,None],risk*b[q,None]]]
            held=np.flatnonzero(q<n)
            query=np.flatnonzero(q>=n)
            blocks=np.array_split(held[np.argsort(g[q[held]],kind='stable')],4)
            for block in blocks:
                support=held[~np.isin(held,block)&masks[tag]['all'][q[held]]]
                assert not np.isin(g[q[support]],g[q[block]]).any()
                wrong=b[q[support]]!=y[q[support]]
                for j,x in enumerate(designs):
                    scale=StandardScaler().fit(x[support])
                    model=LogisticRegression(C=.05).fit(scale.transform(x[support]),wrong)
                    score[q[block],j]=model.decision_function(scale.transform(x[block]))
                    score[q[query],j]+=model.decision_function(scale.transform(x[query]))/4
            mass[q]+=1
        enabled=solo & (mass>=np.where(np.arange(len(ids))<n,1,4))
        scores=score/mass.clip(1)[:,None]
        basic,direct,full=scores.T
        rules=dict(basic=basic>0,direct=direct>0,full=full>0,neural_increment=(full>0)&(basic<=0),
                   error_target_increment=(full>0)&(direct<=0))
        rows={}
        for key,flag in rules.items():
            flag=flag&enabled
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],recurring_solo=common).items()}
            row['test']=int(flag[n:].sum())
            rows[key]=row
        results[tag]=rows
        print(tag,[(k,v['all'],v['recurring_solo'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/calibrate_actual_solo_consensus.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
