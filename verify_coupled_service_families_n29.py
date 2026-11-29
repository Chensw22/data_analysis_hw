"""Refit the spending-family interaction on another whole-order split before freezing its test predictions."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data
from coupled_service_families_n29 import design, policies, score
from verify_zero_receipt_density_n29 import NAME as PARENT, source, sha256, validate_submission, write

NAME='proposal_n29_coupled_service_families'
RULE='prior_confirmed'


def predict(packet):
    p=packet['parent']
    edit=policies(packet['values'],p>=.5,packet['confidence'])[RULE]
    return np.where(edit,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data()
    n=len(y)
    x,cell=design(frame)
    raw=np.empty((n,3))
    for t,q in GroupKFold(8,shuffle=True,random_state=29367).split(x[:n],groups=g):
        assert not np.isin(g[t],g[q]).any()
        raw[q]=score(x,cell,y,t,q)
    results={}
    with np.load(ART/'nov29_coupled_service_families/aligned.npz') as z:
        for field,value in [('ids',ids),('y',y),('cell',cell)]:
            np.testing.assert_array_equal(z[field],value)
        for mode,baseline in [('random','random'),('ordered','ordered'),('replication','random')]:
            b=base[baseline][:n]
            values=raw if mode=='replication' else z[mode][:n]
            editing=policies(values,b,conf[:n])[RULE]
            row={k:count(editing,scope,b!=y) for k,scope in masks[baseline].items()}
            row['accuracy']=float(((b^editing)==y)[masks[baseline]['all']].mean())
            results[mode]=row
        values=z['random'][n:]
        np.testing.assert_array_equal(values,z['ordered'][n:])
    write(ROOT/'reports/nov23_matched_learning_curve/coupled_service_replication.json',results)
    print([(s,v['all'],v['new_orders']) for s,v in results.items()],flush=True)
    if results['replication']['all']['fixed'] < results['replication']['all']['harmed']:
        return
    p,hard,digest=source(PARENT,frame.iloc[n:])
    np.testing.assert_array_equal(base['random'][n:],hard)
    packet=dict(ids=ids[n:],parent=p,values=values,confidence=conf[n:])
    out=ART/NAME
    out.mkdir(exist_ok=True)
    frozen=out/'inputs.npz'
    np.savez_compressed(frozen,**packet)
    prediction=predict(packet)
    with np.load(frozen) as reload:
        again=predict(reload)
        np.testing.assert_array_equal(reload['ids'],ids[n:])
    np.testing.assert_array_equal(prediction,again)
    edit=(prediction>=.5)!=hard
    np.testing.assert_array_equal(edit,policies(values,hard,conf[n:])[RULE])
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=again)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(f.read_text()).get('file_sha256')==check['sha256'] for f in (ROOT/'reports').glob('*/online_attempts/*.json'))
    manifest=dict(**check,version=NAME.removeprefix('proposal_'),parents={PARENT:digest},training_rows=n,
                  model_sha256=sha256(frozen),reload_difference=0,changed=int(edit.sum()))
    summary=dict(version=manifest['version'],rule=RULE,local=results,test_state_counts=np.bincount(cell[n:][edit],minlength=4).tolist(),
                 limitation='Refitting changes the likelihood training partition. The same labeled passengers and incumbent replay are reused.')
    for folder in [out,ROOT/'reports'/NAME]:
        write(folder/'manifest.json',manifest)
        write(folder/'selection.json',summary)
    print(manifest,summary['test_state_counts'],flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
