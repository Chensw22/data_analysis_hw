"""Tree-defined and smooth metric neighborhoods using disjoint donor bookings."""
from pathlib import Path
import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.support_d13.run import raw
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows,teacher
from experiments.catboost_single_missing_d03.run import CATEGORIES
ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'artifacts/challenge_d13'

def feature(vote,prob,query,weight):
    w=weight/np.maximum(weight.sum(1,keepdims=True),1.e-8)
    diff=vote-prob
    align=1-abs(query[:,None]-prob)
    return np.column_stack([np.sum(w*diff,axis=1),np.sum(w*diff*(align-.8)*4,axis=1),
             np.sum(w*prob,axis=1)-query,np.sum(w*diff*(prob-.5)*2,axis=1)])

def kernel(tag, x,y,g,ids):
    t,q=get_rows(tag)
    assert not np.intersect1d(g[t],g[q]).size
    # Build separate proximity trees for each bank. Neither donor labels nor
    # query labels contribute to those trees.
    banks=[]
    for fit,read in GroupKFold(3,shuffle=True,random_state=1313).split(t,groups=g[t]):
        tr,donor=t[fit],t[read]
        assert not np.intersect1d(g[tr],g[donor]).size
        m=CatBoostClassifier(iterations=180,depth=6,learning_rate=.075,l2_leaf_reg=5,
                           thread_count=2,random_seed=1313,verbose=False,allow_writing_files=False)
        m.fit(x.iloc[tr],y[tr],cat_features=sorted(CATEGORIES))
        table=x.iloc[np.r_[donor,q]]
        leaf=m.calc_leaf_indexes(table,thread_count=2)
        p=m.predict_proba(table,thread_count=2)[:,1]
        # Weighted leaf means at early and late boosting stages. Small leaves
        # are shrunk toward a zero effect using 8 virtual observations.
        a=[]
        for lo,hi in ((0,60),(60,180)):
            count=len(donor)
            bins=leaf[:,lo:hi]+np.arange(hi-lo)*64
            d,r=bins[:count],bins[count:]
            mass=np.bincount(d.ravel(),minlength=(hi-lo)*64)[r]
            den=mass+8.
            residual=y[donor]-p[:count]
            def estimate(v):
                return np.bincount(d.ravel(),weights=np.repeat(v,hi-lo),minlength=(hi-lo)*64)[r]/den
            u=estimate(residual)
            b=estimate(p[:count])-p[count:,None]*mass/den
            h=estimate(residual*(p[:count]-.5))
            a.extend([u.mean(1),b.mean(1),h.mean(1),np.mean(u*b,1),np.mean(u*mass**.5,1)])
        banks.append(np.column_stack(a))
    return np.mean(banks,axis=0),q

def smooth(tag,ids,y,g,rawdata):
    t,q=get_rows(tag)
    assert not np.intersect1d(g[t],g[q]).size
    v,_=teacher(tag,ids,t,q)
    p,query=v[:len(t)],v[len(t):]
    path=(ROOT/f'artifacts/independent_booking_partition_d05/fold{tag[3:]}.npz' if tag.startswith('alt')
          else ROOT/f'artifacts/tabicl_hierarchical_regions_d04/{tag}_geometry.npz')
    with np.load(path) as bank:
        emb=bank['coordinates' if tag.startswith('alt') else 'coords']
        np.testing.assert_array_equal(bank['q'],q)
    norm=lambda v:v/np.linalg.norm(v[:len(t)].std(axis=0))
    rawx=norm(rawdata['raw'][np.r_[t,q]])
    geo,demo=[norm(rawdata[k][np.r_[t,q]]) for k in ('spatial','demographic')]
    views=[np.c_[norm(emb),rawx,v*2],np.c_[geo,demo*.65],np.c_[norm(rawdata['receipt'][np.r_[t,q]]),v*1.5]]
    out=[]
    for data in views:
        a=[]
        for chunk in np.array_split(np.arange(len(q)),1+len(q)//256):
            d=cdist(data[len(t)+chunk],data[:len(t)],'sqeuclidean')
            idx=d.argpartition(127,axis=1)[:,:128]
            dist=np.take_along_axis(d,idx,axis=1)
            w=1./np.bincount(g[t])[g[t][idx]]
            local=[]
            for k in (6,32,96):
                width=np.partition(dist,k-1,axis=1)[:,k-1:k]
                aweight=np.exp(-dist/np.maximum(width,.0001))*w
                local.append(feature(y[t][idx],p[idx],query[chunk],aweight))
            a.append(np.hstack(local))
        out.append(np.vstack(a))
    return np.hstack(out),q

if __name__=='__main__':
    with threadpool_limits(2):
        x,y,g,ids=load_manifest()
        data=raw(ids)
        for k in CATEGORIES:
            x[k]=x[k].fillna('__MISSING__').astype(str)
        for tag in ['full']+[f'{p}{k}' for p in ('fold','alt') for k in range(5)]:
            dst=OUT/f'kernel_{tag}.npz'
            if dst.exists():continue
            leaf,q=kernel(tag,x,y,g,ids)
            views,r=smooth(tag,ids,y,g,data)
            np.testing.assert_array_equal(q,r)
            np.savez_compressed(dst,ids=ids[q],q=q,leaf=leaf,views=views)
            print(tag,leaf.shape,views.shape,flush=True)
