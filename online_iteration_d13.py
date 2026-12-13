"""December 13 model-level comparison. Shared release and receipt checks with D11."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.special import expit
from kaggle_workflow import sha256
from online_iteration_d11 import freeze, odds, replay, snapshot, submit
from scored_category_incumbent import load as champion

ROOT=Path(__file__).resolve().parent
A=ROOT/'artifacts'
R=ROOT/'reports/online_iteration_d13'
BATCH='d13'

def baseline():
    ids,y,p,_,_=champion()
    return ids[len(y):],p[len(y):]

def export(name,ids,parent,old,new,weight,method,paths,validation,*,members=None):
    packet=dict(ids=ids,parent=parent,new=new,old=old,weight=weight,recipe='increment')
    if members is not None:
        packet.update(members=members,recipe='four_members')
    for a in (parent,old,new):
        assert a.shape==(4277,) and np.isfinite(a).all() and np.all((a>=0)&(a<=1))
    pred=replay(packet)
    # Independently verify the released class decisions with probability odds ratios.
    def ratio(a):
        x=np.clip(a,1e-7,1-1e-7)
        return x/(1-x)
    shift=(ratio(new)/ratio(old))**weight
    expected=ratio(parent)
    if members is not None:
        m=ratio(members)*shift
        expected=expected*ratio((m/(1+m)).mean(0))/ratio(members.mean(0))
    else:
        expected=expected*shift
    np.testing.assert_array_equal(pred>=.5,expected>=1.)
    import pandas as pd
    from hashlib import sha256 as digest
    csv=pd.DataFrame(dict(PassengerId=ids,Transported=pred>=.5)).to_csv(index=False)
    key=digest(csv.encode()).hexdigest()
    for rec in (ROOT/'reports').glob('*/online_attempts/*.json'):
        if json.loads(rec.read_text()).get('file_sha256')==key:
            raise SystemExit(f'Skipped {name}: duplicate {rec.parent.parent.name}')
    meta=dict(reference='59755884',method=method,exploratory=True,validation=validation,
              sources={str(path.relative_to(ROOT)):sha256(path) for path in paths},
              independent_class_check=True)
    return freeze(name,packet,meta,batch=BATCH)

def build(name):
    ids,p=baseline()
    if name=='deck_g':
        path=ROOT/'experiments/manifest_d13/prediction.npz'
        with np.load(path) as z:
            np.testing.assert_array_equal(z['ids'],ids)
            np.testing.assert_array_equal(z['parent'],p)
            new=np.where(z['eligible'],expit(z['specialist'][:,0]),p)
        return export(name,ids,p,p,new,.5,
            'G deck without observed positive spend. Scan each side on training bookings for a high-transport interval, fit a penalized logistic specialist with route, age and sleep interactions, average its log odds with the current prediction.',
            [path,path.with_name('run.py')],{'historical_proxy':[18,15],'alternate_proxy':[78,56],
            'current_fold4':[2,1],'counts':'fixed, harmed. Reused for model selection.'})
    if name.startswith('prior_'):
        from experiments.challenge_d13.gate import models,inputs,metrics
        s=inputs()
        for k,prob,desc in models(s):
            if k==name:
                return export(name,ids,p,p,prob[-len(p):],1.,desc,[ROOT/'experiments/challenge_d13/gate.py',
                  A/'dec02_audit_exact_profile_donors/aligned.npz'],metrics(s,prob))
    raise ValueError(name)

if __name__=='__main__':
    action=sys.argv[1]
    if action=='build':
        for name in sys.argv[2:]:
            build(name)
    elif action=='submit':
        assert len(sys.argv)==3
        submit('proposal_d13_'+sys.argv[2],batch=BATCH)
    elif action=='status':
        snapshot(batch=BATCH)
    else:
        raise SystemExit('build / submit / status')
