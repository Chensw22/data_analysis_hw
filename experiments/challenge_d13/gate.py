"""Measure which native disagreements should override the inherited binary decision."""
import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from pathlib import Path
from online_iteration_d11 import odds
from experiments.lightpfn_d02.run import load_manifest
from scored_category_incumbent import load as current
from scored_partner_incumbent import load
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[2]
A=ROOT/'artifacts'

def inputs():
    s=dict(np.load(A/'final_ten_d10/source.npz'))
    ids,y,p,k,late=load()
    for key,val in [('ids',ids),('y',y),('parent',p),('known',k)]:
        np.testing.assert_array_equal(s[key],val)
    n=len(y)
    ref=current()
    np.testing.assert_array_equal(ref[0],ids)
    p[n:]=ref[2][n:]
    x,lab,g,i=load_manifest()
    np.testing.assert_array_equal(i,ids)
    np.testing.assert_array_equal(y,lab)
    with np.load(A/'dec02_audit_exact_profile_donors/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        vote=z['parent'].astype(float)*2-1
    s.update(p=p,latest=ref[2],mask=ref[3],x=x,g=g,vote=vote)
    return s

def metrics(s,alt):
    n=len(s['y'])
    k=s['known']
    y=s['y']
    prev=s['p'][:n]>=.5
    change=(alt[:n]>=.5)!=prev
    fixed=(prev!=y)&change&k
    harm=(prev==y)&change&k
    diff=fixed.astype(int)-harm.astype(int)
    test=(s['p'][n:]>=.5)!=(alt[n:]>=.5)
    return dict(fixed=int(fixed.sum()),harmed=int(harm.sum()),net=int(diff.sum()),
                folds=[int(diff[s['fold']==i].sum()) for i in range(5)],changes=int(test.sum()))

def models(s):
    x=s['x']
    v=s['vote']
    p=s['p']
    n=len(s['y'])
    nat=odds(s['native'])
    reg=nat[:,2].copy()
    with np.load(A/'proposal_d12_second_category_order_reversed/prediction_packet.npz') as z:
        np.testing.assert_array_equal(z['ids'],s['ids'][n:])
        reg[n:]=odds(z['new'])
    cell=s['cell']
    sleep=cell==0
    zero=cell<2
    earth=x.HomePlanet.eq('Earth').fillna(False).to_numpy(bool)
    deck=x.Deck.eq('G').fillna(False).to_numpy(bool)
    solo=x.BookingSize.to_numpy()==1
    margin=odds(p)
    consensus=np.stack([nat[:,0],reg,nat[:,5],nat[:,6]],axis=1)
    med=np.median(consensus,axis=1)
    stable=np.all(np.sign(consensus)==-v[:,None],axis=1)
    # Concentrate the previous booking decision in the strata where global
    # training evidence weakens. Never consult the public score of a row.
    for name,m in [('sleep',sleep),('earth_sleeper',sleep&earth),('dry_g',zero&deck),('solo_dry',zero&solo)]:
        yield 'prior_'+name,expit(margin+v*np.log(2)*m), 'Double inherited vote odds only for '+name
    yield 'majority_override',expit(margin+v*np.log(2)*~stable),'Require a unanimous native objection before overruling the original booking classifier'
    yield 'context_excess',expit(margin+np.where(stable,np.sign(med)*np.min(abs(consensus),axis=1)*.5,0)),'Add the minimum evidence shared by four native contexts against the legacy vote'
    # Estimate the reliability of the discrete vote separately from continuous evidence.
    # Train and validate among booking-disjoint groups of the SAME outer holdout.
    z=np.column_stack([zero,sleep,earth,solo,deck,x.Age.fillna(27).to_numpy()<=12,
                       (cell==2),stable,abs(med).clip(0,2),consensus.std(1).clip(0,1)])
    off=margin-v*np.log(2)
    for name,features in [('state',z[:,:7]),('stability',z[:,7:]),('joint',z)]:
        data=np.c_[v[:,None]*features,off[:,None]*features,med[:,None]*features,v,off,med]
        pred=np.full(len(p),np.nan)
        test=[]
        for fold in range(5):
            q=np.flatnonzero(s['known'] & (s['fold']==fold))
            gr=s['g'][q]
            def fit(a,b):
                head=LogisticRegression(C=.08,fit_intercept=False,max_iter=400).fit(data[a],s['y'][a])
                return head.decision_function(data[b])
            for tr,va in GroupKFold(4,shuffle=True,random_state=1313).split(q,groups=gr):
                assert not np.intersect1d(gr[tr],gr[va]).size
                pred[q[va]]=fit(q[tr],q[va])
            test.append(fit(q,slice(n,None)))
        pred[n:]=np.mean(test,axis=0)
        for weight in (.35,1):
            desc='Within-fold four-way booking cross-fit of inherited-vote versus continuous evidence by '+name
            yield 'gate_'+name+('_soft' if weight<1 else '_full'),expit((1-weight)*margin+weight*pred),desc

if __name__=='__main__':
    with threadpool_limits(1):
        s=inputs()
        for name,p,desc in models(s):
            print(name,metrics(s,p))
