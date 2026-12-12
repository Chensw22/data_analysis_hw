"""Average a fixed second ordinal order for two nominal three-level fields."""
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
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from experiments.antithetic_feature_signs_d11.run import sources,WEIGHT
from experiments.antithetic_feature_signs_d11.export import compare
from online_iteration_d12 import odds,replay,freeze
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/native_symmetry_d12/category_order'
REPORT=ROOT/'reports/native_symmetry_d12'
FIELDS=('HomePlanet','Destination')


def worker(tag,c,negative,shift=1):
    import torch
    from causilo import CausiloClassifier
    from causilo.v1_5.data.encoding import FeatureEncoder
    from causilo.v1_5.data.columns import CanonicalColumns
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    assert shift in (1,2)
    folder=OUT if shift==1 else OUT.parent/'category_cycle'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{tag}_{c}_{negative}.npz'
    if path.exists():print('cached',path.name,flush=True);return
    x,y,g,ids=load_manifest();s,q,qids,_,source=sources(tag,c)
    np.testing.assert_array_equal(ids[q],qids)
    assert not np.intersect1d(g[s],g[q]).size
    if not len(q):
        np.savez_compressed(path,q=q,ids=ids[q],support=s,p=np.array([]),seconds=0.)
        return
    encoder,encoded=FeatureEncoder.fit(x.iloc[s])
    columns=CanonicalColumns.fit(encoded,effective_rows=len(s))
    names=[x.columns[i] for i in encoder.categorical_columns]
    locations=[names.index(k) for k in FIELDS]
    for j in locations:
        assert len(np.unique(encoded[np.isfinite(encoded[:,j]),j]))==3
    with np.load(ROOT/f'artifacts/native_context_d11/{tag}_{c}.npz') as z:
        np.testing.assert_array_equal(z['columns'],columns.order)
        original_signs=z['signs'];original_classes=z['classes']
    native_fit=FeatureEncoder.fit
    native_transform=FeatureEncoder.transform
    def recode(values):
        result=values.copy()
        for j in locations:
            finite=np.isfinite(result[:,j]);result[finite,j]=(result[finite,j]+shift)%3
        np.testing.assert_array_equal(np.isnan(result),np.isnan(values))
        return result
    def fit(table,**kwargs):
        enc,values=native_fit(table,**kwargs)
        assert enc.categorical_columns==encoder.categorical_columns
        return enc,recode(values)
    def transform(self,table,**kwargs):
        return recode(native_transform(self,table,**kwargs))
    def plan(**kwargs):
        p=make_ensemble_plan(**kwargs)
        return replace(p,feature_signs=p.feature_signs*(-1 if negative else 1))
    start=perf_counter()
    model=CausiloClassifier(checkpoint_path=WEIGHT,device='cpu',n_estimators=8,
                            random_state=441,max_context=2048,use_kv_cache=True)
    with patch.object(FeatureEncoder,'fit',side_effect=fit),patch.object(FeatureEncoder,'transform',transform):
        with patch.object(CanonicalColumns,'fit',return_value=columns),patch('causilo.v1_5.data.ensemble.make_ensemble_plan',plan):
            model.fit(x.iloc[s],y[s])
        state=model._engine.state.dataset
        np.testing.assert_array_equal(state.columns.order,columns.order)
        np.testing.assert_array_equal(state.ensemble.feature_signs,original_signs*(-1 if negative else 1))
        np.testing.assert_array_equal(state.ensemble.class_permutations,original_classes)
        assert state.ensemble.feature_views==(0,0,0,0,1,1,2,2)
        p=np.concatenate([model.predict_proba(x.iloc[q[k:k+64]])[:,1] for k in range(0,len(q),64)])
        chosen=np.linspace(0,len(q)-1,9,dtype=int)[::-1]
        back=model.predict_proba(x.iloc[q[chosen]])[:,1]
        np.testing.assert_allclose(back,p[chosen],atol=5e-6,rtol=0)
    np.savez_compressed(path,q=q,ids=ids[q],support=s,labels=y[s],p=p,
                        columns=columns.order,signs=state.ensemble.feature_signs,
                        source_sha256=source,weight_sha256=sha256(WEIGHT),seconds=perf_counter()-start,
                        recoded_fields=np.array(FIELDS),shift=shift,repeat_max=float(abs(back-p[chosen]).max()))
    print('category_order',shift,tag,c,negative,len(q),round(perf_counter()-start,1),flush=True)


def export():
    _,y,_,_=load_manifest()
    result=dict(reference='59682644',method='Use one additional fixed ordinal order for HomePlanet and Destination: finite training/query codes become(code+1)%3. Freeze the original canonical columns, signs, supports, label codes and mixed preprocessing. Average its positive/negative pair equally with the scored original pair.',
                scope='Two category orders are averaged; this is not complete permutation symmetrization.',
                sources={},exploratory=True)
    for tag in ('full','fold4'):
        with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
            data={k:z[k] for k in ('ids','parent','old','members','recipe','weight')}
            q=z['q'];current=z['p'];paired=z['new']
        arms=[]
        for negative in (0,1):
            a=np.full(len(q),np.nan)
            for c in range(6):
                path=OUT/f'{tag}_{c}_{negative}.npz'
                with np.load(path) as z:
                    pos=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[pos],z['q'])
                    np.testing.assert_array_equal(data['ids'][pos],z['ids'])
                    assert np.isnan(a[pos]).all();a[pos]=z['p']
                result['sources'][str(path.relative_to(ROOT))]=sha256(path)
            assert np.isfinite(a).all();arms.append(odds(a))
        data['new']=expit((2*odds(paired)+arms[0]+arms[1])/4)
        p=replay(data)
        np.savez_compressed(OUT/f'{tag}_export.npz',q=q,p=p,**data)
        if tag=='full':full=data;result['changed_best']=int(np.sum((p>=.5)!=(current>=.5)))
        else:result['held_fold4']=compare(y[q],current,p)
    result['proposal']=freeze('second_category_order',full,result)
    (REPORT/'category_order.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2),flush=True)


def export_reversed():
    """Use the scored negative-only direction with the fixed second category order."""
    _,y,_,_=load_manifest()
    result=dict(reference='59682644',
                method='Replace the regional component with the eight globally negative views under the fixed second HomePlanet/Destination order. Keep its existing0.5 coefficient, four-terminal probability average and tree partner effect.',
                direction_control='59683004 previously scored0.83680 using the negative-only direction with the original category order.',
                selection='The two-order average, the new-order sign pair and the new-order original-sign arm all duplicate scored CSVs. The negative-only arm is distinct; use it as the final model-level encoding comparison, without changing coefficients.',
                exploratory=True,sources={})
    for tag in ('full','fold4'):
        with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
            data={k:z[k] for k in ('ids','parent','old','members','recipe','weight')}
            q=z['q'];current=z['p']
        negative=np.full(len(q),np.nan)
        for c in range(6):
            path=OUT/f'{tag}_{c}_1.npz'
            with np.load(path) as z:
                pos=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[pos],z['q'])
                np.testing.assert_array_equal(data['ids'][pos],z['ids'])
                assert np.isnan(negative[pos]).all();negative[pos]=z['p']
            result['sources'][str(path.relative_to(ROOT))]=sha256(path)
        assert np.isfinite(negative).all()
        data['new']=negative;p=replay(data)
        path=OUT/f'{tag}_reversed_export.npz'
        np.savez_compressed(path,q=q,p=p,**data)
        if tag=='full':full=data;result['changed_best']=int(np.sum((p>=.5)!=(current>=.5)))
        else:
            result['held_fold4']=compare(y[q],current,p)
            result['held_replay_packet']=dict(path=str(path.relative_to(ROOT)),sha256=sha256(path))
    result['proposal']=freeze('second_category_order_reversed',full,result)
    (REPORT/'category_order_reversed.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2),flush=True)


def export_cycle(tag):
    """Save two local comparisons; this does not reserve or submit another entry."""
    import pandas as pd
    from kaggle_workflow import validate_submission
    folder=OUT.parent/'category_cycle'
    _,y,_,_=load_manifest()
    with np.load(OUT/f'{tag}_reversed_export.npz') as z:
        base={k:z[k] for k in ('ids','parent','old','members','recipe','weight')}
        q=z['q'];current=z['p'];second=z['new']
    with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
        np.testing.assert_array_equal(q,z['q']);first=z['reverse']
    third=np.full(len(q),np.nan);hashes={}
    for c in range(6):
        path=folder/f'{tag}_{c}_1.npz'
        with np.load(path) as z:
            pos=np.searchsorted(q,z['q']);np.testing.assert_array_equal(q[pos],z['q'])
            np.testing.assert_array_equal(base['ids'][pos],z['ids'])
            assert np.isnan(third[pos]).all();third[pos]=z['p']
        hashes[str(path.relative_to(ROOT))]=sha256(path)
    assert np.isfinite(third).all()
    candidates={'third_order':third,
                'three_order_mean':expit((odds(first)+odds(second)+odds(third))/3)}
    result=dict(reference='59755884',sources=hashes,candidates={})
    for name,new in candidates.items():
        dest=folder/name;dest.mkdir(exist_ok=True)
        packet=dict(**base,new=new);p=replay(packet)
        path=dest/f'{tag}.npz';np.savez_compressed(path,q=q,p=p,**packet)
        with np.load(path) as z:np.testing.assert_array_equal(replay(z),p)
        record=dict(changed_best=int(np.sum((p>=.5)!=(current>=.5))),saved_replay_max_difference=0,
                    packet_sha256=sha256(path))
        if tag=='full':
            csv=dest/'submission.csv'
            pd.DataFrame(dict(PassengerId=base['ids'],Transported=p>=.5)).to_csv(csv,index=False)
            record['manifest']=validate_submission(csv,ROOT/'data/official/test.csv')
            record['duplicate_receipts']=[str(r.relative_to(ROOT)) for r in (ROOT/'reports').glob('*/online_attempts/*.json')
                                          if json.loads(r.read_text()).get('file_sha256')==record['manifest']['sha256']]
        else:
            record['production']=compare(y[q],current,p)
            record['native']=compare(y[q],second,new)
        result['candidates'][name]=record
    report=REPORT/'post_batch_category_cycle.json';study=json.loads(report.read_text());study[tag]=result
    report.write_text(json.dumps(study,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='sources'},indent=2),flush=True)


if __name__=='__main__':
    if sys.argv[1]=='cycle_export':export_cycle(sys.argv[2])
    elif sys.argv[1]=='export':
        export()
        export_reversed()
    else:
        import torch
        with threadpool_limits(2),patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',2):
            worker(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 1)
