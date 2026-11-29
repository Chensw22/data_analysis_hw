"""Apply the passenger/companion receipt likelihood to the scored age-missing incumbent."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count
from cabin_basket_champion_n29 import source
from passenger_companion_charge_dependence_n29 import OUT, policies
from tied_cabin_age_releases_n29 import NAME as PARENT, data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n29_age_companion_retail'
RULE='own_personal_peer_retail_increment'


def edit(scores, multi, b, conf):
    return policies(scores,multi,b,conf)[RULE]


def replay(packet):
    p=packet['parent']
    flag=edit(packet['scores'],packet['multi'],p>=.5,packet['confidence'])
    return np.where(flag,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,conf,first,masks,solo,same=data()
    n=len(y)
    p,b,digest=source(PARENT,f.iloc[n:])
    assert digest=='facb87b807659825270b934a22d23e28b076077d922a494254d43854c9cfea2f'
    file=OUT/'aligned.npz'
    result={}
    with np.load(file) as cache:
        for key,val in [('ids',ids),('y',y),('multi',~solo),('fold',folds['random']),('ordered_fold',folds['ordered'])]:
            np.testing.assert_array_equal(cache[key],val)
        for tag in ['random','ordered','replication']:
            src='random' if tag=='replication' else tag
            age=first[src]^~same[src]
            np.testing.assert_array_equal(age[n:],b)
            scores=cache[tag]
            flag=edit(scores,~solo,age,conf)
            hard=age^flag
            changes=flag[:n]
            wrong=age[:n]!=y
            row={s:count(changes,m,wrong) for s,m in masks[src].items()}
            row['retained_consensus']=count(changes,masks[src]['hard']&same[src][:n],wrong)
            row['accuracy']=float((hard[:n]==y)[masks[src]['all']].mean())
            row['parent_accuracy']=float((age[:n]==y)[masks[src]['all']].mean())
            assert row['all']['fixed']>row['all']['harmed']
            result[tag]=row
            if tag=='random':
                test=scores[n:]
                prediction=hard[n:]
            else:
                np.testing.assert_array_equal(test,scores[n:])
                np.testing.assert_array_equal(prediction,hard[n:])
    dst=ART/NAME
    dst.mkdir(exist_ok=True)
    model=dst/'inputs.npz'
    np.savez_compressed(model,parent=p,scores=test,confidence=conf[n:],multi=~solo[n:],ids=ids[n:])
    with np.load(model) as packet:
        pred=replay(packet)
    np.testing.assert_array_equal(pred>=.5,prediction)
    with np.load(model) as packet:
        again=replay(packet)
    np.testing.assert_array_equal(pred,again)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert check['sha256']=='3a3df1dd83dd8d1990ce6d34241da62e80c75188410ea75c6d23c145736a997e'
    assert not any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    delta=int((b!=prediction).sum())
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},
              model_sha256=sha256(model),changed=delta,reload_difference=0))
        write(folder/'selection.json',dict(version=version,rule=RULE,cache_sha256=sha256(file),
              validation=result,changed_from_age=delta,changed_from_cabin=int((prediction!=first['random'][n:]).sum()),
              limitation='Archived policies were screened on overlapping labels. The extra split retrains this challenger but retains the random incumbent; only three public predictions change.'))
    print(check,result,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
