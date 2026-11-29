"""Retest the paying-passenger partition proposal and freeze the exact file if it transfers."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from all_service_partition_dependence_n29 import BITS, design, policies, predict
from coupled_service_champion_n29 import NAME as PARENT, data, source
from verify_zero_receipt_density_n29 import sha256, validate_submission, write

NAME='proposal_n29_paying_service_partitions'


def edits(scores,b,conf,paid):
    return paid & policies(scores,b,conf)['both_sizes']


def replay(packet):
    p=packet['parent']
    flags=edits(packet['scores'],p>=.5,packet['confidence'],packet['paid'])
    return np.where(flags,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    x,cell=design(frame)
    mask=(frame[FEES].to_numpy()>0)@BITS
    scores=np.zeros((n,15,2))
    for t,hold in GroupKFold(8,shuffle=True,random_state=29701).split(x[:n],groups=g):
        q=hold[cell[hold]>0]
        assert not np.isin(g[t],g[q]).any()
        scores[q]=predict(x,mask,y,g,t,q)
    results={}
    with np.load(ART/'nov29_all_service_partition_dependence/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        np.testing.assert_array_equal(z['y'],y)
        np.testing.assert_array_equal(z['random'][n:],z['ordered'][n:])
        test_scores=z['random'][n:]
        for mode,parent_scheme in [('random','random'),('ordered','ordered'),('replication','random')]:
            b=base[parent_scheme][:n]
            val=scores if mode=='replication' else z[mode][:n]
            flags=edits(val,b,conf[:n],cell[:n]>0)
            pop=masks[parent_scheme]
            r={k:count(flags,m,b!=y) for k,m in pop.items()}
            r['accuracy']=float(((flags^b)==y)[pop['all']].mean())
            results[mode]=r
    write(ROOT/'reports/nov23_matched_learning_curve/paying_partition_replication.json',results)
    print([(k,v['all'],v['new_orders']) for k,v in results.items()],flush=True)
    if results['replication']['all']['fixed']<=results['replication']['all']['harmed']:
        return
    p,b,digest=source(PARENT,frame.iloc[n:])
    np.testing.assert_array_equal(b,base['random'][n:])
    packet=dict(parent=p,scores=test_scores,confidence=conf[n:],paid=cell[n:]>0,ids=ids[n:])
    out=ART/NAME
    out.mkdir(exist_ok=True)
    frozen=out/'inputs.npz'
    np.savez_compressed(frozen,**packet)
    prob=replay(packet)
    with np.load(frozen) as restored:
        checkprob=replay(restored)
    np.testing.assert_array_equal(prob,checkprob)
    edit=edits(test_scores,b,conf[n:],cell[n:]>0)
    np.testing.assert_array_equal(prob>=.5,b^edit)
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prob>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prob,reload_probability=checkprob)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(f.read_text()).get('file_sha256')==check['sha256'] for f in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in [out,ROOT/'reports'/NAME]:
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,model_sha256=sha256(frozen),
                  parents={PARENT:digest},changed=int(edit.sum()),reload_difference=0))
        write(folder/'selection.json',dict(version=version,rule='paying and both partition sizes',local=results,
             limitation='Paying subgroup selected using the first two splits. The replication refits the likelihood on the same labeled passengers.'))
    print(check,'affected',int(edit.sum()),flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
