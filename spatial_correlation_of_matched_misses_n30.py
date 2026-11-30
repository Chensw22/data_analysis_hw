"""Test for clustering of matched exceptions across independent bookings and evaluate cross-domain spatial residuals."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,count,tree
from audit_shared_failure_directions_n29 import test_consensus
from distinguish_persistent_spending_exceptions_n29 import assignments
from matched_receipt_risk_sets_n29 import design
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

RADII=(8,32,128)
OUT=ART/'nov30_spatial_correlation_matched_misses'


def geometry(frame):
    c=frame.Cabin.str.split('/',expand=True)
    return (c[0]+c[2]).fillna('?').to_numpy(),pd.to_numeric(c[1]).to_numpy()


def permutation_diagnostic(a,b,groups,lane,pos):
    rows=np.r_[a,b];n=len(a);edge1,edge2=np.triu_indices(2*n,k=1)
    valid=(groups[rows[edge1]]!=groups[rows[edge2]])&(edge1%n!=edge2%n)
    valid&=(lane[rows[edge1]]==lane[rows[edge2]])&(lane[rows[edge1]]!='?')
    dist=abs(pos[rows[edge1]]-pos[rows[edge2]])
    # Preserve dependence of labels from the same booking across multiple matched pairs.
    parent=np.arange(n)
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    first={}
    for i,row in enumerate(rows):
        j=first.setdefault(groups[row],i%n)
        parent[root(i%n)]=root(j)
    _,component=np.unique([root(i) for i in range(n)],return_inverse=True)
    rng=np.random.default_rng(30309)
    flips=rng.choice([-1,1],size=(1000,component.max()+1))
    swaps=np.r_[np.ones((1,n)),flips[:,component]]
    signs=np.c_[swaps,-swaps]
    values=[];counts=[]
    for r in RADII:
        keep=valid&(dist<=r)
        u,v=edge1[keep],edge2[keep]
        counts.append(len(u));values.append((signs[:,u]*signs[:,v]).mean(1))
    vals=np.column_stack(values)
    standardized=(vals-vals[1:].mean(0))/vals[1:].std(0).clip(1e-8)
    return dict(cases=n,permutation_blocks=int(component.max()+1),cross_order_edges=counts,
                observed_alignment=vals[0].tolist(),null_mean=vals[1:].mean(0).tolist(),
                max_radius_adjusted_p=float((1+(standardized[1:].max(1)>=standardized[0].max()).sum())/1001))


def local_terms(bank,q,z,residual,lane,pos,dom,g):
    # Per radius and domain, sum residuals from OTHER orders in this cabin lane,
    # using one vote per order. The ridge prior shrinks unsupported terms to zero.
    size=pd.Series(g[bank]).map(pd.Series(g[bank]).value_counts()).to_numpy()
    terms=np.zeros((len(q),len(RADII),3))
    for loc in np.unique(lane[q]):
        if loc=='?':continue
        there=np.flatnonzero(lane[bank]==loc);here=np.flatnonzero(lane[q]==loc)
        if not len(there):continue
        d=abs(pos[q[here],None]-pos[bank[there]])
        for j,r in enumerate(RADII):
            w=np.exp(-d/r)/size[there];w[d>4*r]=0
            for c in range(3):
                take=dom[bank[there]]==c
                den=3+w[:,take]@(expit(z[there[take]])*(1-expit(z[there[take]])))
                terms[here,j,c]=(w[:,take]@residual[there[take]])/den
    return terms


def slopes(h,y,offset,domains):
    from scipy.optimize import minimize
    out=np.zeros((3,h.shape[1]))
    for c in range(3):
        sel=domains==c;x=h[sel];p=offset[sel];target=y[sel]
        def loss(w):
            score=p+x@w
            return np.logaddexp(0,score).sum()-target@score+8*w@w,x.T@(expit(score)-target)+16*w
        sol=minimize(loss,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
        assert sol.success;out[c]=sol.x
    return out


def scores(x,full,g,lane,pos,dom,y,t,q):
    # Three-way order rotation: grow the baseline, construct the spatial reference
    # map, and learn how strongly its residuals transfer on a third set of orders.
    blocks=[t[h] for _,h in GroupKFold(3,shuffle=True,random_state=30313).split(t,groups=g[t])]
    result=[]
    for k in range(3):
        a,bank,cal=blocks[k],blocks[(k+1)%3],blocks[(k+2)%3]
        assert not np.isin(g[a],g[np.r_[bank,cal,q]]).any() and not np.isin(g[bank],g[np.r_[cal,q]]).any()
        assert not np.isin(g[cal],g[q]).any()
        model=tree().fit(x[a],y[a])
        zbank=model.predict(x[bank],raw_score=True);query=np.r_[cal,q]
        z=model.predict(x[query],raw_score=True)
        direct=tree().fit(full[a],y[a]).predict(full[q],raw_score=True)
        features=local_terms(bank,query,zbank,y[bank]-expit(zbank),lane,pos,dom,g)
        own=features[np.arange(len(query)),:,dom[query]]
        preds=[]
        for matrix in [own,features.reshape(len(query),-1)]:
            beta=slopes(matrix[:len(cal)],y[cal],z[:len(cal)],dom[cal])
            preds.append(z[len(cal):]+np.einsum('ij,ij->i',matrix[len(cal):],beta[dom[q]]))
        result.append(np.c_[z[len(cal):],direct,*preds])
    return np.stack(result,axis=1)


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    _,svc,dom,logmax,_=design(f)
    lane,pos=geometry(f);groups=f.PassengerId.str[:4].to_numpy()
    core,previous=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~previous.any(1);ref=base['random'][:n]
    reg,fee,berth,party=matrices(f)
    cat=pd.get_dummies(pd.Series(lane),dtype=float).to_numpy()
    x=np.c_[reg,fee,cat,party]
    full=np.c_[x,berth]
    hard=test_consensus(f,y,ids)
    report=dict(radii=list(RADII),method='Within-domain matched pairs are flipped in connected booking blocks. The one-sided test compares clustering of same case/control signs across distinct orders, correcting over three radii. For prediction, learn the spatial relation between spending domains on different calibration orders than those providing neighboring labels or fitting the nonspatial pilot. Whole outer orders are held out.',matched={},splits={})
    for name,zone in dict(zero=(dom[:n]==0)&ref,personal=(dom[:n]==2)&~ref).items():
        a,b,_=assignments(f,g,ref,y,quiet&zone,svc,logmax,conf)
        report['matched'][name]=permutation_diagnostic(a,b,g,lane,pos)
    print(report['matched'],flush=True)
    OUT.mkdir(exist_ok=True)
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),3,4))
        for k in range(9):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=scores(x,full,groups,lane,pos,dom,y,t,q))
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores']
        b=base[tag];signed=raw*np.where(b,-1.,1.)[:,None,None]
        plain,direct,own,joint=signed.mean(1).T
        stable=(signed[:,:,3]>0).all(1)
        rules=dict(direct=joint>0,spatial_increment=(joint>0)&(plain<=0),
                   other_domains=(joint>0)&(own<=0),stable_other=stable&(own<=0),
                   over_tree_and_self=stable&(own<=0)&(direct<=0),
                   above_margin=stable&(joint-own>conf)&(joint-plain>conf))
        rows={}
        for name,r in rules.items():
            flag=r&same[tag]&(lane!='?')
            row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],unreached=quiet,
                persistent_personal=quiet&(dom[:n]==2)&~ref).items()}
            row['test']=int(flag[n:].sum());row['hard_test']=int((flag[n:]&hard).sum())
            rows[name]=row
        report['splits'][tag]=rows
        print(tag,[(k,v['all'],v['persistent_personal'],v['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/spatial_correlation_of_matched_misses_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
