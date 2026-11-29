"""Freeze the joint no-recorded-charge evidence on the verified age-distribution parent."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from cabin_basket_champion_n29 import source
from pending_broad_challenger_review_n29 import REPORT, absence
from tied_cabin_age_releases_n29 import NAME as PARENT, data
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n29_age_joint_absence'


def replay(packet):
    p=packet['parent']
    flag=absence(packet['scores'],p>=.5,packet['confidence'],packet['zero'],packet['solo'])['joint']
    return np.where(flag,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,conf,first,masks,solo,same=data()
    n=len(y)
    p,b,digest=source(PARENT,f.iloc[n:])
    assert digest=='facb87b807659825270b934a22d23e28b076077d922a494254d43854c9cfea2f'
    zero=~f[FEES].gt(0).any(axis=1).to_numpy()
    review=json.loads(REPORT.read_text())
    checked=review['models']['age/simultaneous_service_absence/joint']
    file=ART/'nov29_simultaneous_service_absence/aligned.npz'
    assert sha256(file)==review['combined_replay']['source_sha256']['simultaneous_service_absence']
    for tag,report in checked.items():
        assert report['age']['all']['fixed']>report['age']['all']['harmed'],tag
    with np.load(file) as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        test=z['random'][n:]
        for tag in folds:
            age=first[tag]^~same[tag]
            np.testing.assert_array_equal(age[n:],b)
            np.testing.assert_array_equal(z[tag][n:],test)
            flag=absence(z[tag],age,conf,zero,solo)['joint']
            assert count(flag[:n],masks[tag]['all'],age[:n]!=y)==checked[tag]['age']['all']
    dst=ART/NAME
    dst.mkdir(exist_ok=True)
    packet=dict(parent=p,scores=test,confidence=conf[n:],zero=zero[n:],solo=solo[n:],ids=ids[n:])
    model=dst/'inputs.npz'
    np.savez_compressed(model,**packet)
    pred=replay(packet)
    with np.load(model) as cache:
        again=replay(cache)
    np.testing.assert_array_equal(pred,again)
    np.testing.assert_array_equal(pred>=.5,b^flag[n:])
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    verify=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert verify['sha256']==checked['random']['sha256']
    assert not any(json.loads(v.read_text()).get('file_sha256')==verify['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**verify,version=version,training_rows=n,parents={PARENT:digest},
              model_sha256=sha256(model),changed=int(flag[n:].sum()),reload_difference=0))
        write(folder/'selection.json',dict(version=version,model_cache_sha256=sha256(file),
              local={k:v['age'] for k,v in checked.items()},
              rule='No recorded positive spending, joint model for the observed service subset contradicts the scored age version and exceeds marginal service evidence by its confidence.',
              limit='Additional splits reuse the same labeled people. The tested 3-passenger peer changes are disjoint from these changes and were omitted after they lowered the public parent score.'))
    print(verify,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
