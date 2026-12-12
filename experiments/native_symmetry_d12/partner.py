"""Give the scored Causilo views ten frozen, label-free partner measurements."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import json
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
sys.path.insert(0,str(ROOT/'artifacts/causilo_d02/packages'))
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from experiments.antithetic_feature_signs_d11.run import sources,WEIGHT
from experiments.antithetic_feature_signs_d11.export import compare
from online_iteration_d12 import odds,replay,freeze
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_symmetry_d12/partner'
REPORT=ROOT/'reports/native_symmetry_d12'


def prepare():
    """Materialize label-free partner measurements without loading CatBoost beside Torch."""
    from experiments.lq_partner_loss_d11.run import build_features
    OUT.mkdir(parents=True,exist_ok=True)
    x,y,g,ids=build_features()
    np.savez_compressed(OUT/'fields.npz',ids=ids,groups=g,labels=y,
                        names=np.array(x.columns[15:],dtype=str),values=x.iloc[:,15:].to_numpy(float))
    print('Prepared ten frozen partner measurements for12970 passengers',flush=True)


def layout(x,s):
    from causilo.v1_5.data.encoding import FeatureEncoder
    from causilo.v1_5.data.columns import CanonicalColumns
    enc,a=FeatureEncoder.fit(x.iloc[s])
    col=CanonicalColumns.fit(a,effective_rows=len(s))
    cats=[x.columns[i] for i in enc.categorical_columns]
    counts=[] if enc.categorical is None else [cats[i]+'_count' for i in enc.categorical.log_counts]
    names=cats+counts+[x.columns[i] for i in enc.numerical_columns]
    assert len(names)==a.shape[1]
    return col,np.array(names)[col.order]


def worker(tag,c,negative):
    import torch
    from causilo import CausiloClassifier
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    OUT.mkdir(parents=True,exist_ok=True)
    path=OUT/f'{tag}_{c}_{negative}.npz'
    if path.exists():print('cached',path.name,flush=True);return
    raw,y,g,ids=load_manifest()
    fields=OUT/'fields.npz'
    with np.load(fields) as z:
        for a,b in [(y,z['labels']),(g,z['groups']),(ids,z['ids'])]:np.testing.assert_array_equal(a,b)
        extra=pd.DataFrame(z['values'],columns=z['names'])
    x=pd.concat([raw,extra],axis=1)
    assert x.shape[1]==25
    s,q,qids,_,source=sources(tag,c)
    np.testing.assert_array_equal(ids[q],qids)
    assert not np.intersect1d(g[s],g[q]).size
    if not len(q):
        np.savez_compressed(path,q=q,ids=ids[q],support=s,p=np.array([]),seconds=0.)
        return
    oldcol,oldnames=layout(raw,s);newcol,names=layout(x,s)
    with np.load(ROOT/f'artifacts/native_context_d11/{tag}_{c}.npz') as z:
        np.testing.assert_array_equal(oldcol.order,z['columns']);original=z['signs'];classes=z['classes']
    original_by_name=dict(zip(oldnames,original.T,strict=True))
    expected_signs=[]
    def factory(**kwargs):
        plan=make_ensemble_plan(**kwargs)
        signs=plan.feature_signs.copy()
        for i,name in enumerate(names):
            if name in original_by_name:signs[:,newcol.groups[i]]=original_by_name[name]
        if negative:signs=-signs
        expected_signs.append(signs[:,newcol.groups])
        return replace(plan,feature_signs=signs)
    start=perf_counter()
    model=CausiloClassifier(checkpoint_path=WEIGHT,device='cpu',n_estimators=8,
                            random_state=441,max_context=2048,use_kv_cache=True)
    with patch('causilo.v1_5.data.ensemble.make_ensemble_plan',factory):model.fit(x.iloc[s],y[s])
    state=model._engine.state.dataset
    np.testing.assert_array_equal(state.columns.order,newcol.order)
    np.testing.assert_array_equal(state.ensemble.feature_signs,expected_signs[0])
    np.testing.assert_array_equal(state.ensemble.class_permutations,classes)
    assert state.ensemble.feature_views==(0,0,0,0,1,1,2,2)
    for name in oldnames:
        np.testing.assert_array_equal(state.ensemble.feature_signs[:,np.flatnonzero(names==name)[0]],
                                      original_by_name[name]*(-1 if negative else 1))
    p=np.concatenate([model.predict_proba(x.iloc[q[k:k+48]])[:,1] for k in range(0,len(q),48)])
    chosen=np.linspace(0,len(q)-1,9,dtype=int)[::-1]
    back=model.predict_proba(x.iloc[q[chosen]])[:,1]
    np.testing.assert_allclose(back,p[chosen],atol=5e-6,rtol=0)
    np.savez_compressed(path,q=q,ids=ids[q],support=s,labels=y[s],p=p,
                        feature_names=np.array(x.columns,dtype=str),encoded_names=names,signs=state.ensemble.feature_signs,
                        source_sha256=source,fields_sha256=sha256(fields),weight_sha256=sha256(WEIGHT),seconds=perf_counter()-start,
                        repeat_max=float(abs(back-p[chosen]).max()))
    print('partner',tag,c,negative,len(q),round(perf_counter()-start,1),flush=True)


def export():
    from experiments.booking_party_matching_d06 import run as original
    _,y,_,_=load_manifest()
    result=dict(reference='59682644',method='Causilo receives the ten frozen cross-booking partner fields. Retain original15 feature signs by name, supports, label codes and preprocessing; use eight original and eight globally reversed views.',
                novelty='Previously partner fields changed Causilo support retrieval only; they were used as native inputs in CatBoost and TabICL. This supplies them to the scored Causilo itself.',
                sources={},parts={},exploratory=True)
    fulls={}
    for tag in ('full','fold4'):
        with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
            q=z['q'];ids=z['ids'];parent=z['p'];old=z['new']
            corrected_members=expit(odds(z['members'])+.5*(odds(z['new'])-odds(z['old'])))
        arms=[]
        for negative in (0,1):
            a=np.full(len(q),np.nan)
            for c in range(6):
                path=OUT/f'{tag}_{c}_{negative}.npz'
                with np.load(path) as z:
                    pos=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[pos],z['q'])
                    np.testing.assert_array_equal(ids[pos],z['ids'])
                    assert np.isnan(a[pos]).all();a[pos]=z['p']
                result['sources'][str(path.relative_to(ROOT))]=sha256(path)
            assert np.isfinite(a).all();arms.append(a)
        new=expit((odds(arms[0])+odds(arms[1]))/2)
        if tag=='full':
            with np.load(ROOT/'artifacts/proposal_rank_first_cross_booking_partner_features/prediction_packet.npz') as z:
                np.testing.assert_array_equal(z['ids'],ids);tree_effect=odds(z['new'])-odds(z['old'])
        else:
            with np.load(original.OUT/f'{tag}.npz') as z,np.load(original.RAW/f'{tag}.npz') as b:
                np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(b['ids'],ids)
                tree_effect=odds(z['real'])-odds(b['p'][b['arms'].tolist().index('raw')])
        native_effect=odds(new)-odds(old)
        variants={mode:dict(ids=ids,parent=parent,old=np.full(len(q),.5),new=expit(effect),weight=.25,recipe='increment')
                  for mode,effect in [('additional',native_effect),('replacement',native_effect-tree_effect)]}
        variants['regional']=dict(ids=ids,parent=parent,old=old,new=new,members=corrected_members,weight=.5,recipe='four_members')
        for mode,packet in variants.items():
            p=replay(packet)
            if mode=='regional':
                direct=expit(odds(expit(odds(corrected_members)+.5*native_effect).mean(0))
                             +odds(parent)-odds(corrected_members.mean(0)))
            else:
                effect=native_effect if mode=='additional' else native_effect-tree_effect
                direct=expit(odds(parent)+.25*effect)
            np.testing.assert_allclose(p,direct,atol=2e-14,rtol=0)
            np.savez_compressed(OUT/f'{tag}_{mode}.npz',q=q,native15=old,native25=new,tree_effect=tree_effect,p=p,**packet)
            info=dict(changed_best=int(np.sum((p>=.5)!=(parent>=.5))))
            if tag=='full':fulls[mode]=packet
            else:info['production']=compare(y[q],parent,p);info['native']=compare(y[q],old,new)
            result['parts'][f'{tag}_{mode}']=info
    result['proposals']={mode:freeze(f'causilo_partner_{mode}',packet,
                      dict(method=result['method'],mode=mode,study='reports/native_symmetry_d12/partner.json',
                           regional_formula='If mode=regional: replace the scored15-field native region component in all four terminals by the paired25-field component at its existing0.5 coefficient; preserve the tree partner effect.',
                           held_fold4=result['parts'][f'fold4_{mode}'],exploratory=True)) for mode,packet in fulls.items()}
    (REPORT/'partner.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='export':export()
    else:
        import torch
        with threadpool_limits(2),patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',1):
            worker(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]))
