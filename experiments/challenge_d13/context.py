"""Causilo with side-specific positions and honest prior/peer contrasts."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest,model_factory
from experiments.receipt_index_directions_d05.run import get_rows,teacher
from time import monotonic
ROOT=Path(__file__).resolve().parents[2]

def design(tag):
    x,y,g,ids=load_manifest()
    t,q=get_rows(tag)
    assert len(np.intersect1d(g[t],g[q]))==0
    values,_=teacher(tag,ids,t,q)
    idx=np.r_[t,q]
    # Other training orders define the tree score of each support example.
    # For the queries, use the average of the same three models.
    with np.load(ROOT/f'artifacts/tabicl_support_prevalence_d04/{tag}_teacher.npz') as a:
        for j in range(3):
            assert not np.intersect1d(g[t[a['inner']==j]],g[t[a['inner']!=j]]).size
    hazard=pd.Series(np.nan,index=x.index)
    hazard.iloc[idx]=logit(np.clip(values,.005,.995))
    x['Expected']=hazard
    others=hazard.groupby(g).transform('sum')-hazard
    count=hazard.groupby(g).transform('count')-1
    x['TravelParty']=others/(count+1.)
    lane=x.Deck+x.Side
    pos=(x.CabinNumber+.5)/(1+x.CabinNumber.groupby(lane).transform('max'))
    x['Position']=pos.where(x.Side=='S',-pos)
    bills=x[['RoomService','Spa','VRDeck','FoodCourt','ShoppingMall']]
    personal=bills.iloc[:,:3].sum(axis=1,min_count=3)
    retail=bills.iloc[:,3:].sum(axis=1,min_count=2)
    x['PrivateShare']=(personal-retail)/(1+personal+retail)
    x['Price']=np.log1p(x.TotalPaid+.5*(bills>0).sum(axis=1))
    assert np.isfinite(x.loc[idx,['Expected','TravelParty']]).all().all()
    return x,y,g,ids,t,q

def run(tag):
    import torch
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    x,y,g,ids,t,q=design(tag)
    start=monotonic()
    m=model_factory('causilo_full')()
    m.fit(x.iloc[t],y[t])
    np.testing.assert_array_equal(m._engine.state.dataset.targets,y[t])
    p=m.predict_proba(x.iloc[q])[:,1].astype(float)
    assert np.isfinite(p).all()
    if tag!='full':
        print('native',int(((p>=.5)==y[q]).sum()),len(q))
    path=ROOT/f'artifacts/challenge_d13/context_{tag}.npz'
    np.savez_compressed(path,ids=ids[q],p=p,t=t,q=q)
    with np.load(path) as z:
        np.testing.assert_array_equal(p,z['p'])
    print(tag,len(q),'seconds',monotonic()-start,flush=True)

if __name__=='__main__':
    with threadpool_limits(3):
        run(sys.argv[1])
