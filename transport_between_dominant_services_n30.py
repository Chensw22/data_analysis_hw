"""Predict a passenger from labels of other dominant services using comparable within-service spending ranks."""
import json

import numpy as np
from scipy.special import logit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from audit_shared_failure_directions_n29 import test_consensus
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

OUT=ART/'nov30_transport_between_dominant_services'
FAMILIES=((0,3,4),(1,2))


def design(f):
    reg,_,cabin,party=matrices(f)
    # Leave the focal service identity out of the representation used across domains.
    # The four booking fields describe party size, position, peer sleep and peer childhood.
    context=np.c_[reg,cabin,party[:,:4]]
    v=f[FEES].fillna(0).to_numpy()
    maxval=v.max(1)
    service=np.where(maxval>0,v.argmax(1),-1)
    parts=np.zeros((len(v),8))
    for family in FAMILIES:
        selected=np.isin(service,family)
        other=[i for i in range(5) if i not in family]
        own=np.sort(v[selected][:,family],axis=1)[:,::-1]
        rest=np.sort(v[selected][:,other],axis=1)[:,::-1]
        parts[selected,:own.shape[1]]=own
        parts[selected,3:3+rest.shape[1]]=rest
        parts[selected,6]=np.sum(v[selected][:,family],axis=1)
        parts[selected,7]=np.sum(v[selected][:,other],axis=1)
    return context,np.log1p(parts),f[FEES].isna().sum(axis=1).to_numpy(),service


def common(context,parts,missing,svc,t):
    ranks=np.zeros_like(parts)
    for s in range(5):
        bank=t[svc[t]==s]
        active=np.flatnonzero(svc==s)
        for j in range(parts.shape[1]):
            vals=np.sort(parts[bank,j])
            q=parts[active,j]
            ranks[active,j]=(.5*(np.searchsorted(vals,q)+np.searchsorted(vals,q,'right'))+.5)/(len(vals)+1)
    return np.c_[context,parts,ranks,missing]


def model(x,y,t,q):
    return tree().set_params(num_leaves=9,min_child_samples=26,reg_lambda=6).fit(x[t],y[t]).predict(x[q],raw_score=True)


def prior(y):
    return logit((np.sum(y)+1)/(len(y)+2))


def fit(context,parts,missing,svc,y,t,q):
    x=common(context,parts,missing,svc,t)
    score=np.zeros((len(q),5))
    for family in FAMILIES:
        training=t[np.isin(svc[t],family)]
        # Conventional pooling retains the original winning service identity as a control.
        named=np.c_[x,np.eye(6)[svc+1]]
        all_queries=np.flatnonzero(np.isin(svc[q],family))
        score[all_queries,0]=model(named,y,training,q[all_queries])
        for s in family:
            h=np.flatnonzero(svc[q]==s)
            target=t[svc[t]==s]
            score[h,1]=model(x,y,target,q[h])
            p=prior(y[target])
            donors=[]
            for source in family:
                if source==s:continue
                bank=t[svc[t]==source]
                donors.append(model(x,y,bank,q[h])+p-prior(y[bank]))
            score[h,2]=np.mean(donors,axis=0)
            score[h,3]=np.min(donors,axis=0)
            score[h,4]=np.max(donors,axis=0)
    return score


def rules(raw,b,conf):
    pooled,native,average=raw[:,:3].T*np.where(b,-1.,1.)
    all_oppose=np.where(b,raw[:,4]<0,raw[:,3]>0)
    return dict(pooled=pooled>0,native=native>0,donor=average>0,
                donors_only=all_oppose&(native<=0),shared=all_oppose&(native>0),
                transferred=all_oppose&(average-native>conf),
                transfer_over_pooled=all_oppose&(pooled<=0)&(average-native>conf),
                native_over_donors=(native>0)&(average<=0)&(native-average>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,solo,same=data();n=len(y)
    cx,parts,miss,svc=design(f);paid=svc>=0
    groups=f.PassengerId.str[:4].to_numpy()
    core,rep=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    quiet=core&~rep.any(1);hard=test_consensus(f,y,ids)
    OUT.mkdir(exist_ok=True)
    report=dict(method='Hold out an entire dominant service from each donor classifier. Canonicalize amounts by their rank within the personal or retail family and empirical quantile in the dominant-service population of training orders. Transfer each donor logit using the target-service class prior. Native and pooled models see the same focal manifest; the pooled control additionally knows the service identity. All validation queries exclude their entire order from all learned distributions.',splits={})
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),5))
        for k in range(9):
            t=np.flatnonzero((fold!=k)&paid[:n])
            q=np.flatnonzero((fold==k)&paid[:n]) if k<8 else n+np.flatnonzero(paid[n:])
            assert not np.isin(groups[t],groups[q]).any()
            cache=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not cache.exists():np.savez_compressed(cache,t=t,ids=ids[q],labels=y[t],scores=fit(cx,parts,miss,svc,y,t,q))
            with np.load(cache) as z:
                for field,val in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[field],val)
                raw[q]=z['scores']
        b=base[tag];rows={}
        for name,rule in rules(raw,b,conf).items():
            rows[name]={}
            for code,zone in dict(all=paid,personal=np.isin(svc,FAMILIES[0]),retail=np.isin(svc,FAMILIES[1])).items():
                flag=rule&zone&same[tag]
                row={s:count(flag[:n],m,b[:n]!=y) for s,m in dict(masks[tag],unreached=quiet).items()}
                row['test']=int(flag[n:].sum());row['hard_test']=int((hard&flag[n:]).sum())
                rows[name][code]=row
        report['splits'][tag]=rows
        print(tag,[(k,v['personal']['all'],v['personal']['unreached'],v['personal']['test']) for k,v in rows.items()],flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/transport_between_dominant_services_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
