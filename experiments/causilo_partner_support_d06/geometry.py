"""Select actual author support row IDs without consuming training or query outcomes."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.spatial.distance import cdist
from experiments.booking_party_matching_d06.pairs import manifest
from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256

OUT=ROOT/'artifacts/causilo_partner_support_d06'
REPORT=ROOT/'reports'/OUT.name
BASE=ROOT/'artifacts/causilo_four_member_context_d02'
ALTERNATE=ROOT/'artifacts/independent_booking_partition_d05'
PROTOCOL=REPORT/'protocol.json'
ARMS=('ordinary','real','sham')


def descriptors():
    records,_,_,groups,ids=manifest(ROOT)
    source=ROOT/'artifacts/booking_party_matching_d06/pairs.npz'
    assert sha256(source)=='038b4b5faae3f65c12f00ea95e80a1cbe3b766850b076dfd6caebff6ee1d4f33'
    partners=[]; attrs=[]
    with np.load(source) as z:
        for name in ARMS[1:]:
            lookup=dict(zip(z['booking'],z[name],strict=True))
            companions=np.array([lookup[b] for b in groups])
            for g,p in lookup.items():
                if p>=0:assert lookup[p]==g and p!=g
            partners.append(companions)
            missing=np.full(10,np.nan)
            attrs.append(np.array([records[i].summary if i>=0 else missing for i in companions]))
    links=np.stack(partners)
    np.testing.assert_array_equal(links[0]>=0,links[1]>=0)
    return ids,groups,links,np.stack(attrs)


def encode(attrs,train):
    center=np.nanmedian(attrs[0,train],axis=0)
    scale=np.nanstd(attrs[0,train],axis=0).clip(.05)
    return np.concatenate((np.clip(np.nan_to_num((attrs-center)/scale,nan=0.),-5.,5.),np.isnan(attrs)),axis=2)


def ratio(coordinates,candidates,queries,original,scale):
    ans=np.zeros(len(candidates))
    for first in range(0,len(candidates),256):
        ask=coordinates[candidates[first:first+256]]
        def kernel(bank):
            return np.exp(-cdist(ask,coordinates[bank],metric='sqeuclidean')/(2*scale)).mean(1)
        ans[first:first+len(ask)]=np.log(kernel(queries)+1e-12)-np.log(kernel(original)+1e-12)
    return ans


def selection(pool,ask,groups,links,coord,c):
    covered=links[0]>=0
    ordinary=pool[:2048]
    matched=ask[covered[ask]]
    protected=np.isin(groups[pool],np.unique(links[:,ask])) | ~covered[pool]
    record=dict(query=int(len(ask)),matched_query=int(len(matched)),frozen_candidate_rows=int(protected.sum()),
                frozen_support_rows=int(protected[:2048].sum()))
    if not len(matched):
        return np.tile(np.sort(ordinary),(3,1)),record|dict(replacements=0)
    source=ordinary[covered[ordinary]]
    rng=np.random.default_rng(60105+c)
    i,j=rng.choice(source,size=(2,1024),replace=True)
    scale=float(np.median(np.square(coord[0,i]-coord[0,j]).sum(1)))
    assert scale>0
    rows=[np.sort(ordinary)]
    remove=[(1024,1536,192),(1536,2048,192)]
    add=[(2048,2560,192),(2560,3072,96),(3072,3584,64),(3584,4096,32)]
    gaps=[]
    # Identical eligibility and rank-bin counts in both arms, independent of any label distribution.
    for v in coord:
        scores=ratio(v,pool,matched,source,scale)
        selected=np.arange(len(pool))<2048
        for a,b,k in remove+add:
            candidates=np.flatnonzero(~protected[a:b])+a
            assert len(candidates)>=k,(a,b,k,len(candidates))
            sign=1 if a<2048 else -1
            chosen=candidates[np.argsort(sign*scores[candidates],kind='stable')[:k]]
            selected[chosen]=a>=2048
        assert selected.sum()==2048 and selected[protected].tolist()==(np.flatnonzero(protected)<2048).tolist()
        assert (selected[2048:]).sum()==384 and np.all(selected[:1024])
        rows.append(np.sort(pool[selected]))
        gaps.append(float(scores[selected & ~protected].mean()-scores[:2048][~protected[:2048]].mean()))
    record.update(bandwidth_squared=scale,replacements=384,changed_between_arms=int(len(np.setdiff1d(rows[1],rows[2]))),
                  average_density_log_ratio_improvement=gaps)
    return np.stack(rows),record


def plan(tag,x,ids,groups,links,attrs):
    train,q=get_rows(tag)
    assert not np.intersect1d(groups[train],groups[q]).size and len(train)>=4096
    D,routing=distances(x,train,q)
    original_path=ROOT/'artifacts/causilo_joint_4096_d05'/f'{tag}.npz'
    if original_path.exists():
        with np.load(original_path) as z:
            np.testing.assert_array_equal(z['route'],routing)
            np.testing.assert_array_equal(z['t'],train)
            np.testing.assert_array_equal(z['q'],q)
            np.testing.assert_array_equal(z['ids'],ids[q])
            cached=z['pools']
    else:
        cached=None
    vec=encode(attrs,train)
    plans=[];stats=[];sources=[]
    for c in range(6):
        cand=train[np.argsort(D[:,c],kind='stable')[:4096]]
        if cached is not None:np.testing.assert_array_equal(np.sort(cand),cached[c])
        ask=q[routing==c]
        arms,stat=selection(cand,ask,groups,links,vec,c)
        if tag.startswith('alt'):
            path=ALTERNATE/f'fold{tag[3:]}_context_reference.npz'
            with np.load(path) as z:
                np.testing.assert_array_equal(z['route'],routing)
                np.testing.assert_array_equal(z['ids'],ids[q])
                np.testing.assert_array_equal(z['support'][c],arms[0])
        else:
            path=BASE/f'{tag}_cluster{c}.npz'
            with np.load(path) as z:
                np.testing.assert_array_equal(z['train'],arms[0])
                np.testing.assert_array_equal(z['query'],ask)
        sources.append(sha256(path))
        assert np.isin(arms,train).all() and np.all(np.diff(arms,axis=1)>0)
        plans.append(arms);stats.append(stat)
    file=OUT/f'{tag}_plan.npz'
    arr=dict(support=np.stack(plans),q=q,routing=routing,matched=links[0,q]>=0,ids=ids[q],
             train=train,sources=sources,protocol=sha256(PROTOCOL))
    if not file.exists():
        np.savez_compressed(file,**arr)
    with np.load(file) as z:
        for name,val in arr.items():np.testing.assert_array_equal(z[name],val)
    return stats


if __name__=='__main__':
    import json
    from experiments.lightpfn_d02.run import load_manifest
    from threadpoolctl import threadpool_limits
    x,_,g,ids=load_manifest()
    recorded,groups,links,attrs=descriptors()
    np.testing.assert_array_equal(ids,recorded);np.testing.assert_array_equal(g,groups)
    with threadpool_limits(1):
        plans={tag:plan(tag,x,ids,g,links,attrs) for tag in sys.argv[1:]}
    (REPORT/'geometry.json').write_text(json.dumps(plans,indent=2)+'\n')
    for t,v in plans.items():print(t,sum(z['matched_query'] for z in v),sum(z['changed_between_arms'] for z in v if z['replacements']),flush=True)
