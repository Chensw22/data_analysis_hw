"""Replicate two disjoint basket-end corrections before exporting a new test file."""
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count,data,tree
from conditional_basket_stop_n29 import layouts,score
from simultaneous_service_absence_n29 import matrices,evidence
from verify_zero_receipt_density_n29 import NAME as PARENT,source,sha256,validate_submission,write

NAME='proposal_n29_basket_end_evidence'


def edits(b,confidence,scope,values):
    prior,ind,joint=values.T
    return scope&((joint>=0)!=b)&((np.where(b,1.,-1.)*confidence+joint-ind>=0)!=b)


def run():
    frame,y,g,ids,folds,conf,base,masks,solo=data();n=len(y)
    reg,_,berth,_=matrices(frame);group=frame.PassengerId.str[:4]
    x=np.c_[reg,berth,np.log1p(group.map(group.value_counts()))]
    bills=frame[FEES].to_numpy();absent=~(bills>0).any(axis=1)
    xp,others,core,eligible,stop=layouts(frame,1);single=eligible&stop
    assert not (absent&single).any()
    z0=np.zeros((n,3));z1=np.zeros((n,3))
    for tr,ho in GroupKFold(8,shuffle=True,random_state=29431).split(g,groups=g):
        assert not np.isin(g[tr],g[ho]).any()
        q=ho[absent[ho]]
        prior=tree().fit(x[tr],y[tr]).predict(x[q],raw_score=True)
        joint=evidence(x,bills,y,solo,tr,q)
        z0[q]=np.c_[prior,prior+joint[:,0],prior+joint[:,1]]
        q=ho[single[ho]];z1[q]=score(xp,others,core,y,tr[eligible[tr]],q)
    report={};scores={}
    for tag in ['random','ordered','replication']:
        label=tag if tag in folds else 'random'
        if tag=='replication':a,b=z0,z1
        else:
            with np.load(ART/'nov29_simultaneous_service_absence/aligned.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);a=z[tag][:,:3]
            with np.load(ART/'nov29_conditional_basket_stop/aligned.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);b=z[tag+'1']
            scores[tag]=(a[n:].copy(),b[n:].copy())
        anchor=base[label][:n];wrong=anchor!=y
        flags=[edits(anchor,conf[:n],s[:n],v[:n]) for s,v in [(absent,a),(single,b)]]
        report[tag]={name:{key:count(flag,m,wrong) for key,m in masks[label].items()} for name,flag in
                     [('no_purchases',flags[0]),('one_purchase',flags[1]),('both',flags[0]|flags[1])]}
    chosen=[i for i,k in enumerate(['no_purchases','one_purchase']) if all(v[k]['all']['fixed']>v[k]['all']['harmed'] for v in report.values())]
    write(ROOT/'reports/nov23_matched_learning_curve/basket_end_replication.json',dict(schemes=report,chosen=chosen))
    print({k:[(s,r['all']) for s,r in v.items()] for k,v in report.items()},chosen,flush=True)
    if not chosen:return
    p,hard,digest=source(PARENT,frame.iloc[n:])
    np.testing.assert_array_equal(hard,base['random'][n:])
    for a,b in zip(scores['random'],scores['ordered']):np.testing.assert_allclose(a,b)
    out=ART/NAME;out.mkdir(exist_ok=True);model=out/'inputs.npz'
    np.savez_compressed(model,ids=ids[n:],parent=p,strength=conf[n:],scopes=np.stack([absent[n:],single[n:]]),
                        scores=np.stack(scores['random']),chosen=chosen)
    def classify(packet):
        current=packet['parent']
        flip=np.logical_or.reduce([edits(current>=.5,packet['strength'],packet['scopes'][j],packet['scores'][j]) for j in packet['chosen']])
        return np.where(flip,np.where(current==.5,np.nextafter(.5,0),1-current),current)
    with np.load(model) as z: pred=classify(z)
    with np.load(model) as z: second=classify(z)
    np.testing.assert_array_equal(pred,second)
    csv=out/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=pred>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=pred,reload_probability=second)).to_csv(out/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(path.read_text()).get('file_sha256')==check['sha256'] for path in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for loc in [out,ROOT/'reports'/NAME]:
        write(loc/'manifest.json',dict(**check,version=version,parents={PARENT:digest},model_sha256=sha256(model),reload_difference=0,
             changed=int(((pred>=.5)!=hard).sum()),training_rows=n))
        write(loc/'selection.json',dict(version=version,chosen=chosen,local=report,
            limitation='The first two splits informed selection; the third retrains the new likelihoods using the same labeled passengers.'))
    print(check,flush=True)


if __name__=='__main__':
    with threadpool_limits(2):run()
