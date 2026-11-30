"""Enumerate complete booking outcomes and estimate registration-dependent pair interactions."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit,logsumexp,softmax
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count,tree
from audit_shared_failure_directions_n29 import test_consensus
from map_broad_rescue_overlap_n30 import restore
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from three_tied_releases_n30 import data

OUT=ART/'nov30_joint_booking_interactions'
REPORT=ROOT/'reports/nov23_matched_learning_curve/joint_booking_interactions_n30.json'


def reach(f,y,ids,folds,conf,base,masks,solo,same):
    n=len(y);core,_=repeated_objections(f,y,ids,folds,conf,base,masks,solo,same)
    active=np.r_[core,test_consensus(f,y,ids)&same['random'][n:]]
    all_rows=np.ones(len(ids),bool)
    paid=f[FEES].gt(0).any(axis=1).to_numpy()
    opinions=[]
    for tag,fold in folds.items():
        def read(folder,m=all_rows):return restore('nov30_'+folder,tag,fold,ids,y,m)
        scores=[read('matched_age_response_surface')[:,1],read('joint_receipt_kernel_density')[:,:,1].mean(1),
                read('transport_between_dominant_services',paid)[:,2],read('matched_receipt_context_swaps',paid)[:,2],
                read('spatial_correlation_matched_misses')[:,:,3].mean(1),read('receipt_conditioned_manifest_trees')[:,:,2].mean(1)]
        enabled=[f.Age.notna(),all_rows,paid,paid,f.Cabin.notna(),all_rows]
        side=np.where(base[tag],-1.,1.)
        opinions.append(np.column_stack([active&m&(side*z>0) for m,z in zip(enabled,scores)]))
    blind=active&~(opinions[0]&opinions[1]).any(1)
    assert (blind[:n]&(base['random'][:n]!=y)).sum()==659
    return blind


def booking_design(frame):
    g=frame.PassengerId.str[:4].to_numpy()
    sets=sorted(pd.Series(np.arange(len(g))).groupby(g).indices.values(),key=lambda a:a[0])
    nominal=frame[['Cabin','HomePlanet','Destination','CryoSleep']].astype('string').fillna('?').to_numpy(dtype=str)
    age=frame.Age.to_numpy()
    width=9
    banks=[]
    for size in sorted({len(z) for z in sets if len(z)>1}):
        members=np.stack([r for r in sets if len(r)==size])
        a,b=np.triu_indices(size,1);left=members[:,a];right=members[:,b]
        same=(nominal[left]==nominal[right])&(nominal[left]!='?')
        age_gap=abs(age[left]-age[right]);both=np.isfinite(age_gap)
        edge=np.stack([np.ones(left.shape),same[:,:,0],same[:,:,1]&same[:,:,2],same[:,:,3],
            (nominal[left,3]!=nominal[right,3])&(nominal[left,3]!='?')&(nominal[right,3]!='?'),
            both&(age_gap<=8),both&(age_gap>=22),np.broadcast_to(b-a==1,left.shape),
            np.full(left.shape,np.log(size))],axis=2).astype(float)
        assert edge.shape[2]==width
        states=((np.arange(2**size)[:,None]>>np.arange(size))&1).astype(float)
        spin=2*states-1
        edges=np.einsum('sp,gpd->gsd',spin[:,a]*spin[:,b],edge,optimize=True)/(size-1)
        banks.append((members,states,edges))
    return banks


def batches(banks,rows,odds,n):
    valid=np.zeros(n,bool);valid[rows]=True
    blocks=[]
    for members,states,edges in banks:
        mask=valid[members]
        assert (mask.all(1)==mask.any(1)).all()
        use=mask.all(1)
        member=members[use]
        if not len(member):continue
        offset=odds[member]@states.T
        nf=np.broadcast_to(states.sum(1),offset.shape)
        phi=np.concatenate([nf[:,:,None],offset[:,:,None],edges[use]],axis=2)
        blocks.append((member,states,offset,phi))
    return blocks


def learn(blocks,y,d):
    prepared=[]
    for people,states,offset,phi in blocks:
        index=y[people].astype(int)@(2**np.arange(people.shape[1]))
        prepared.append((offset,phi[:,:,:d],phi[np.arange(len(people)),index,:d].sum(0)))
    def objective(w):
        val=12*(w@w)/2
        grad=12*w
        for offset,phi,moment in prepared:
            logits=offset+phi@w
            normalize=logsumexp(logits,axis=1)
            val+=normalize.sum()-w@moment
            prob=np.exp(logits-normalize[:,None])
            grad+=np.einsum('gs,gsd->d',prob,phi,optimize=False)-moment
        return val,grad
    res=minimize(objective,np.zeros(d),jac=True,method='L-BFGS-B',options={'maxiter':160,'ftol':1e-12})
    assert res.success,res.message
    return res.x


def fit(x,groups,banks,y,t,q):
    # Predict the structured calibration pool out of booking, separately from
    # the training of the individual probability estimates used at inference.
    odds=np.zeros(len(x));half=np.isin(groups[t],np.random.default_rng(30091).permutation(np.unique(groups[t]))[::2])
    for keep in [half,~half]:
        assert not np.isin(groups[t[keep]],groups[t[~keep]]).any()
        odds[t[~keep]]=tree().fit(x[t[keep]],y[t[keep]]).predict(x[t[~keep]],raw_score=True)
    odds[q]=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
    bank=batches(banks,t,odds,len(x));hold=batches(banks,q,odds,len(x))
    returned=np.repeat(odds[:,None],4,axis=1)
    for j,d in enumerate((2,3,11),1):
        coef=learn(bank,y,d)
        for people,states,offset,feat in hold:
            post=softmax(offset+feat[:,:,:d]@coef,axis=1)
            assert np.allclose(post.sum(1),1)
            returned[people,j]=logit((post@states).clip(.0001,.9999))
    return returned[q]


def run():
    frame,y,g,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);groups=frame.PassengerId.str[:4].to_numpy()
    blind=reach(frame,y,ids,folds,conf,base,masks,solo,same)
    x=np.column_stack(matrices(frame));banks=booking_design(frame)
    saved={};report={};tracking={}
    for tag,part in folds.items():
        ref=base[tag];z=np.empty((len(ids),4))
        for k in range(9):
            if k==8 and tag=='ordered':z[n:]=saved['random'][n:];continue
            t=np.flatnonzero(part!=k);q=np.flatnonzero(part==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(groups[t],groups[q]).any()
            z[q]=fit(x,groups,banks,y,t,q)
        ordinary,independent,exchangeable,conditional=z.T
        eligible=same[tag]&~solo
        margin=np.where(ref,1.,-1.)*conf
        opp=eligible&((conditional>=0)!=ref)
        adv=opp&((margin+conditional-independent>=0)!=ref)
        extra=adv&((margin+conditional-exchangeable>=0)!=ref)
        rules=dict(ordinary=eligible&((ordinary>=0)!=ref),independent=eligible&((independent>=0)!=ref),
                   constant_interaction=eligible&((exchangeable>=0)!=ref),conditional=opp,
                   conditional_only=opp&((independent>=0)==ref)&((exchangeable>=0)==ref),
                   incremental=adv,beyond_constant=extra)
        wrong=ref[:n]!=y;known=masks[tag]['all']
        scopes=dict(all=known,three=known&same[tag][:n],multi=known&eligible[:n],prior_six_unreached=blind[:n],
                    unreached_multi=blind[:n]&~solo[:n],unreached_solo=blind[:n]&solo[:n],new=masks[tag]['new_orders'])
        rec={}
        for name,v in rules.items():
            rec[name]=dict(scores={s:count(v[:n],m,wrong) for s,m in scopes.items()},test=int(v[n:].sum()),
                           prior_six_test=int((v[n:]&blind[n:]).sum()))
        saved[tag]=z;tracking[tag]=rules
        report[tag]=dict(rules=rec,scopes={s:dict(rows=int(m.sum()),errors=int((m&wrong).sum())) for s,m in scopes.items()})
        print(tag,[(k,v['scores']['all'],v['scores']['prior_six_unreached'],v['test']) for k,v in rec.items()],flush=True)
    overlap={}
    for key,v in tracking['random'].items():
        mask=blind[:n]
        wrong=base['random'][:n]!=y
        other=tracking['ordered'][key]
        overlap[key]=dict(at_least_once=count((v|other)[:n],mask,wrong),both=count((v&other)[:n],mask,wrong))
    report['distinct_within_unreached']=overlap
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,fold=folds['random'],ordered_fold=folds['ordered'],blind=blind,**saved)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
