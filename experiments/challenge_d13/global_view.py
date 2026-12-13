"""Apply the current regional encoding and sign reversal to the all-row Causilo term."""
from dataclasses import replace
from pathlib import Path
from time import monotonic
from unittest.mock import patch
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/'artifacts/causilo_d02/packages')]
import numpy as np
import torch
from causilo.v1_5.data.encoding import FeatureEncoder
from causilo.v1_5.data.columns import CanonicalColumns
from causilo.v1_5.data.ensemble import make_ensemble_plan
from experiments.lightpfn_d02.run import load_manifest, model_factory

def run():
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    x,y,g,ids = load_manifest()
    n=len(y)
    assert n==8693 and not np.intersect1d(g[:n],g[n:]).size
    train=x.iloc[:n]
    enc, raw=FeatureEncoder.fit(train)
    order=CanonicalColumns.fit(raw,effective_rows=n)
    names=[x.columns[i] for i in enc.categorical_columns]
    positions=[names.index(k) for k in ('HomePlanet','Destination')]
    original_fit, original_transform = FeatureEncoder.fit, FeatureEncoder.transform
    def recode(a):
        a=a.copy()
        for j in positions:
            use=np.isfinite(a[:,j])
            assert np.isin(a[use,j],[0,1,2]).all()
            a[use,j]=(a[use,j]+1)%3
        return a
    def fit(table,**kwargs):
        e, values=original_fit(table,**kwargs)
        np.testing.assert_array_equal(values,raw)
        return e,recode(values)
    def transform(self,table,**kwargs):
        return recode(original_transform(self,table,**kwargs))
    def plan(**kwargs):
        a=make_ensemble_plan(**kwargs)
        return replace(a, feature_signs=-a.feature_signs)
    start=monotonic()
    m=model_factory('causilo_full')()
    with patch.object(FeatureEncoder,'fit',side_effect=fit),patch.object(FeatureEncoder,'transform',transform):
        with patch.object(CanonicalColumns,'fit',return_value=order),patch('causilo.v1_5.data.ensemble.make_ensemble_plan',plan):
            m.fit(train,y)
        state=m._engine.state.dataset
        np.testing.assert_array_equal(state.targets,y)
        np.testing.assert_array_equal(state.columns.order,order.order)
        ref=make_ensemble_plan(n_features=order.n_groups,n_classes=2,n_estimators=4,random_state=441)
        np.testing.assert_array_equal(state.ensemble.feature_signs,-ref.feature_signs[:,order.groups])
        print('fit',len(y),monotonic()-start,flush=True)
        p=m.predict_proba(x.iloc[n:])[:,1].astype(float)
    with np.load(ROOT/'artifacts/proposal_rank_first_causilo_incumbent/prediction_packet.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids[n:])
        old=z['raw']
    assert p.shape==(4277,) and np.isfinite(p).all()
    dst=ROOT/'artifacts/challenge_d13/global.npz'
    np.savez_compressed(dst,ids=ids[n:],p=p,old=old,order=order.order,signs=state.ensemble.feature_signs)
    with np.load(dst) as saved:
        np.testing.assert_array_equal(saved['p'],p)
    print('global',np.sum((old>=.5)!=(p>=.5)),monotonic()-start)
if __name__=='__main__':
    run()
