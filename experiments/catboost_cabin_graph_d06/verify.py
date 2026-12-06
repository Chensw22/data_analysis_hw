"""Independently check the actual C++ reductions and physical eligibility of every edge."""
import json
from pathlib import Path
import sys

import numpy as np
from catboost import Pool

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.catboost_cabin_graph_d06.graph import construct, induced
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows

def main():
    x,y,groups,_ = load_manifest()
    del y
    num=x[['Age','RoomService','FoodCourt','ShoppingMall','Spa','VRDeck','CabinNumber','BookingSize','TotalPaid']]
    values=num.to_numpy(dtype=float)
    edges,_=construct(x,groups)
    real=edges['real']
    a,b=real.T
    a_deck=x.Deck.fillna('?').to_numpy()
    a_side=x.Side.fillna('?').to_numpy()
    cabin=x.CabinNumber.to_numpy()
    assert np.all((groups[a]==groups[b]) | ((a_deck[a]==a_deck[b]) & (a_side[a]==a_side[b]) & (np.abs(cabin[a]-cabin[b])<=1)))
    assert not np.any(a==b)
    assert set(map(tuple,real))==set(map(tuple,real[:,::-1]))
    # Strings activate the row-oriented native constructor for homogeneous float-only tables.
    table=values.astype(str).tolist()
    pool=Pool(table,feature_names=num.columns.tolist(),graph=real.tolist(),thread_count=1)
    f=pool.get_features()[:,values.shape[1]:].reshape(len(x),values.shape[1],3)
    degree=np.bincount(a,minlength=len(x))
    checks={}
    for j,col in enumerate(num):
        v=values[b,j]
        counts=np.bincount(a[np.isfinite(v)],minlength=len(x))
        sums=np.bincount(a,weights=np.nan_to_num(v),minlength=len(x))
        mins=np.full(len(x),np.inf)
        maxs=np.full(len(x),-np.inf)
        np.minimum.at(mins,a,np.nan_to_num(v,nan=np.inf))
        np.maximum.at(maxs,a,np.nan_to_num(v,nan=-np.inf))
        m=(degree>0)&(counts==degree)
        reference=np.column_stack((sums[m]/degree[m],mins[m],maxs[m]))
        np.testing.assert_allclose(f[m,j,:],reference,rtol=2e-6,atol=1e-5)
        checks[col]={'complete_neighbor_sets':int(m.sum()),'max_absolute_float_difference':float(np.max(np.abs(f[m,j,:]-reference)))}
    t,q=get_rows('fold4')
    subedges=induced(real,q,len(x))
    local=Pool([table[i] for i in q],feature_names=num.columns.tolist(),graph=subedges.tolist(),thread_count=1)
    cut=local.get_features()[:,values.shape[1]:]
    full=pool.slice(q.tolist()).get_features()[:,values.shape[1]:]
    equal=(cut==full)|(np.isnan(cut)&np.isnan(full))
    result=dict(checks=checks,backbone_subset=bool(set(map(tuple,edges['backbone'])).issubset(set(map(tuple,real)))),
                all_true_edges_meet_booking_or_physical_rule=True,fold4=dict(rows=len(q),
                rows_with_graph_aggregate_changed_after_cut=int((~equal).any(axis=1).sum()),
                query_to_train_directed_edges=int((np.isin(a,q)&np.isin(b,t)).sum())))
    assert result['backbone_subset'] and result['fold4']['rows_with_graph_aggregate_changed_after_cut']>0
    (ROOT/'reports/catboost_cabin_graph_d06/visibility.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['fold4'])
if __name__=='__main__':
    main()
