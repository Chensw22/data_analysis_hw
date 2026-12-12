"""Pair the ordinary-context control as well as the scored regional context."""
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from time import perf_counter
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'artifacts/causilo_d02/packages'))
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from experiments.antithetic_feature_signs_d11.run import WEIGHT
from experiments.antithetic_feature_signs_d11.export import compare
from online_iteration_d12 import odds,replay,freeze
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_symmetry_d12/ordinary'
REPORT=ROOT/'reports/native_symmetry_d12'


def worker(tag):
    import torch
    from causilo import CausiloClassifier
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    from causilo.v1_5.data.context_sampling import sample_context_rows
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'{tag}.npz'
    if path.exists():print('cached',tag,flush=True);return
    x,y,groups,ids=load_manifest()
    source=ROOT/f'artifacts/causilo_four_member_context_d02/{tag}_ordinary.npz'
    with np.load(source) as z:t=z['train'];q=z['query'];old=z['p'].astype(float)
    assert not np.intersect1d(groups[t],groups[q]).size
    plans=[]
    def factory(**kwargs):
        plan=make_ensemble_plan(**kwargs);plans.append(plan)
        return replace(plan,feature_signs=-plan.feature_signs)
    model=CausiloClassifier(checkpoint_path=WEIGHT,device='cpu',mode='default',
                            random_state=441,max_context=2048,use_kv_cache=True)
    start=perf_counter()
    with patch('causilo.v1_5.data.ensemble.make_ensemble_plan',factory):model.fit(x.iloc[t],y[t])
    draws=np.stack([t[sample_context_rows(len(t),2048,seed=441,member_index=j,labels=y[t])]
                    for j in range(4)])
    assert len(model._engine.state.members)==len(plans)==4
    for j,state in enumerate(model._engine.state.members):
        np.testing.assert_array_equal(state.dataset.targets,y[draws[j]])
        np.testing.assert_array_equal(state.dataset.ensemble.feature_signs,
                                      -plans[j].feature_signs[j:j+1,state.dataset.columns.groups])
    p=np.concatenate([model.predict_proba(x.iloc[q[k:k+64]])[:,1] for k in range(0,len(q),64)])
    chosen=np.linspace(0,len(q)-1,9,dtype=int)[::-1]
    back=model.predict_proba(x.iloc[q[chosen]])[:,1]
    np.testing.assert_allclose(back,p[chosen],atol=5e-6,rtol=0)
    np.savez_compressed(path,q=q,t=t,supports=draws,ids=ids[q],old=old,reverse=p,
                        paired=expit((odds(old)+odds(p))/2),source_sha256=sha256(source),
                        plan_signs=np.stack([p.feature_signs for p in plans]),
                        weight_sha256=sha256(WEIGHT),seconds=perf_counter()-start,
                        repeat_max=float(abs(back-p[chosen]).max()))
    print('ordinary',tag,len(q),round(perf_counter()-start,1),flush=True)


def export():
    _,y,_,_=load_manifest()
    result=dict(method='Apply the same original/negative sign pairing to the ordinary four-member control, retaining its original sampled supports. The regional numerator already uses sign pairing in59682644; now both sides of the regional logit contrast use it.',
                formula='For each scored terminal subtract0.5*(logit(paired ordinary)-logit(original ordinary)); take the four-probability mean and retain the partner effect.',
                reference='59682644',sources={},exploratory=True)
    for tag in ('full','fold4'):
        with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
            data={k:z[k] for k in ('ids','parent','members','recipe')}
            q=z['q'];sign_delta=.5*(odds(z['new'])-odds(z['old']));current=z['p']
        with np.load(OUT/f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['q'],q);np.testing.assert_array_equal(z['ids'],data['ids'])
            # The ordinary context is subtracted in the scored regional effect.
            data.update(old=z['paired'],new=z['old'],weight=.5)
        data['members']=expit(odds(data['members'])+sign_delta)
        data['parent']=current
        p=replay(data)
        np.savez_compressed(OUT/f'{tag}_export.npz',q=q,p=p,**data)
        result['sources'][tag]=sha256(OUT/f'{tag}.npz')
        if tag=='full':
            full=data;result['changed_best']=int(np.sum((p>=.5)!=(current>=.5)))
        else:result['held_fold4']=compare(y[q],current,p)
    result['proposal']=freeze('ordinary_sign_pair',full,result)
    (REPORT/'ordinary.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='export':export()
    else:
        import torch
        with threadpool_limits(2),patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',2):worker(sys.argv[1])
