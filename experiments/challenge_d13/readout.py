"""Compare additional neighborhood calibrations against the scored neighborhood model."""
from pathlib import Path
import json,sys
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.challenge_d13.kernel import OUT,ROOT
from experiments.lightpfn_d02.run import load_manifest
from experiments.support_d13.run import fit
from scored_neighborhood_incumbent import load,adjustments,proxy,odds

def setup():
    ids,y,current,held,_=load()
    x,_,g,i=load_manifest()
    np.testing.assert_array_equal(i,ids)
    n=len(y)
    nonzero=x[['RoomService','FoodCourt','ShoppingMall','Spa','VRDeck']].sum(axis=1).to_numpy()>0
    earth=x.HomePlanet.eq('Earth').fillna(False).to_numpy(bool)
    gates=dict(all=np.ones(len(g),bool),earth=earth,zero=~nonzero,pay=nonzero,
               away=~earth&nonzero,solo=x.BookingSize.to_numpy()==1)
    views={}
    for tag in [f'{part}{k}' for part in ('fold','alt') for k in range(5)]+['full']:
        with np.load(OUT/f'kernel_{tag}.npz') as z:
            q=z['q']
            np.testing.assert_array_equal(z['ids'],ids[q])
            leaf=z['leaf']
            joint,geo,fare=np.split(z['views'],3,axis=1)
            views[tag]=(q,dict(leaf=leaf,joint=joint,geo=geo,basket=fare,all=np.c_[leaf,joint,geo,fare]))
    anchors={}
    for alt in (False,True):
        i,_,prior,known,_=proxy(alt)
        np.testing.assert_array_equal(ids,i)
        p=expit(odds(prior)+adjustments(ids,prior,alt))
        p[n:]=current[n:]
        anchors['alt' if alt else 'fold']=(prior,p,known)
    return ids,g,y,current,held,views,anchors,gates

def apply(spec,s):
    family,gate,w=spec.split('_')
    ids,g,y,current,held,views,anchors,gates=s
    n=len(y)
    masks=gates[gate]
    def estimate(x,p,y,pred):
        # Gates limit deployment. Fit on all calibration passengers, as in 59789584.
        scale=np.maximum(x.std(axis=0),.005)
        coef=fit(x/scale,p,y,max(1,len(y))*.05,int(w))
        return (pred/scale)@coef
    shifts={}
    for part,(prior,p,known) in anchors.items():
        delta=np.full(len(ids),np.nan)
        rows,cols=[],[]
        for k in range(5):
            q,v=views[f'{part}{k}']
            a=v[family]
            for j in range(4):
                va=(g[q]%4==j)
                tr=~va
                delta[q[va]]=estimate(a[tr],prior[q[tr]],y[q[tr]],a[va])
            rows.append(q)
            cols.append(a)
        np.testing.assert_array_equal(np.isfinite(delta[:n]),known)
        if part=='fold':
            tr=np.concatenate(rows)
            q,v=views['full']
            delta[q]=estimate(np.vstack(cols),prior[tr],y[tr],v[family])
        shifts[part]=delta*masks
    return shifts

def stats(s,shifts,rate=1.):
    ids,g,y,current,held,views,anchors,gates=s
    n=len(y)
    result={}
    for part in ('fold','alt','matched'):
        if part=='matched':
            prior,known=current,held
        else:
            _,prior,known=anchors[part]
        b=prior[:n][known]
        v=shifts['fold' if part=='matched' else part][:n][known]
        a=expit(odds(b)+rate*v)
        ok=(b>=.5)==y[known]
        now=(a>=.5)==y[known]
        score=(np.where(y[known],np.log(a/b),np.log((1-a)/(1-b)))).sum()
        result[part]=[int((~ok&now).sum()),int((ok&~now).sum()),round(float(score),3)]
    test=odds(current[n:])+rate*shifts['fold'][n:]
    result['changes']=int(np.sum((test>=0)!=(current[n:]>=.5)))
    return result

def explore(s):
    bank={}
    for family in ['leaf','geo','joint','basket','all']:
        for w in (0,2):
            raw=apply(f'{family}_all_{w}',s)
            for gate,mask in s[-1].items():
                d={part:v*mask for part,v in raw.items()}
                record=stats(s,d)
                bank[f'{family}_{gate}_{w}']=record
    (ROOT/'reports/online_iteration_d13/kernels.json').write_text(json.dumps(bank,indent=1)+'\n')
    def net(r,k):return r[k][0]-r[k][1]
    for name,r in sorted(bank.items(),key=lambda x:net(x[1],'fold')+net(x[1],'alt')*.25,reverse=True):
        if net(r,'fold')>0 or '_all_' in name:
            print(name,r)
if __name__=='__main__':
    with threadpool_limits(1):
        explore(setup())
