"""Learn cabin-lane composition boundaries without outcome or billing fields, then test held-order risk."""
import json

import numpy as np
import pandas as pd
from scipy.special import xlogy
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from four_tied_releases_n30 import data
from joint_split_search_n30 import OUT as SEARCH

OUT = ART/'nov30_manifest_composition_boundaries'
REPORT = ROOT/'reports/nov23_matched_learning_curve/manifest_composition_boundaries_n30.json'


def design(frame):
    cabin = frame.Cabin.str.split('/',expand=True)
    position = pd.to_numeric(cabin[1]).to_numpy()
    lane = (cabin[0].astype('string')+'/'+cabin[2].astype('string')).fillna('?').to_numpy(str)
    group = frame.PassengerId.str[:4].to_numpy()
    size = pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
    age = np.where(frame.Age.isna(),-1,np.digitize(frame.Age,[6,13,18,30,50,65]))
    columns = [frame.HomePlanet,frame.Destination,frame.CryoSleep,age,np.minimum(size,4)]
    blocks = [pd.get_dummies(pd.Series(c).astype('string').fillna('?'),dtype=float).to_numpy() for c in columns]
    traits = np.column_stack(blocks)
    offsets=np.cumsum([0]+[a.shape[1] for a in blocks])
    names = pd.get_dummies(frame[['HomePlanet','Destination','CryoSleep','VIP']].astype('string').fillna('?'),dtype=float)
    x=np.c_[names,frame.Age.fillna(-1),pd.get_dummies(pd.Series(lane),dtype=float),
            np.nan_to_num(position,nan=-1.),size,pd.to_numeric(frame.PassengerId.str[5:])]
    return x,traits,offsets,group,lane,position


def segments(count,profile,number):
    # A categorical channel contributes sum_j n_j log(n_j / n) to the likelihood.
    n=np.r_[0,count.cumsum()]
    f=np.vstack([np.zeros(profile.shape[1]),profile.cumsum(0)])
    reward=np.full((len(n),len(n)),-np.inf)
    min_size=max(1,min(25,int(n[-1]//number//2)))
    for stop in range(1,len(n)):
        mass=n[stop]-n[:stop]
        pos=f[stop]-f[:stop]
        val=xlogy(pos,np.maximum(pos,0)/mass[:,None]).sum(1)
        reward[:stop,stop]=np.where(mass>=min_size,val,-np.inf)
    best=np.full((number+1,len(n)),-np.inf)
    prev=np.zeros(best.shape,int);best[0,0]=0
    for k in range(1,number+1):
        for stop in range(k,len(n)):
            cand=best[k-1,:stop]+reward[:stop,stop]
            prev[k,stop]=np.argmax(cand);best[k,stop]=cand[prev[k,stop]]
    if not np.isfinite(best[number,-1]):
        return segments(count,profile,number-1)
    edges=[];b=len(n)-1
    for k in range(number,1,-1):
        b=prev[k,b];edges.append(b)
    return np.array(edges[::-1],int)


def local_views(traits,offsets,group,lane,pos,t,q):
    dest=[np.zeros((len(q),5+len(offsets)-1)) for _ in range(3)]
    rng=np.random.default_rng(40253)
    n_splits=[]
    for track in np.unique(lane[q]):
        a=t[(lane[t]==track)&np.isfinite(pos[t])]
        ii=np.flatnonzero((lane[q]==track)&np.isfinite(pos[q]))
        if not len(ii) or len(a)<35:continue
        # Each order entering this lane supplies one profile, irrespective of party size.
        grp=pd.DataFrame(traits[a]).assign(order=group[a],position=pos[a]).groupby('order')
        u=grp.mean().sort_values('position')
        z=u.pop('position').to_numpy()
        val=u.to_numpy()
        bins=np.unique(np.quantile(z,np.linspace(0,1,min(49,1+len(z)//10))))[1:-1]
        cell=np.searchsorted(bins,z,side='right')
        unique,cell=np.unique(cell,return_inverse=True)
        cuts=np.array([z[cell==k].min() for k in range(1,len(unique))])
        count=np.bincount(cell)
        blocks=max(1,min(7,len(z)//72,len(count)))
        global_mean=(val.sum(0)+.25)/(len(z)+1.)
        total=np.zeros((len(count),val.shape[1]))
        np.add.at(total,cell,val)
        permuted=np.zeros_like(total)
        np.add.at(permuted,cell,val[rng.permutation(len(z))])
        n_splits.append(blocks)
        for array,edge in zip(dest,(segments(count,total,blocks),np.unique(np.linspace(0,len(count),blocks+1).astype(int)[1:-1]),
                                    segments(count,permuted,blocks)),strict=True):
            # Only the cuts are taken from a shuffled map. Estimate the real
            # local profile in all three, so the control is equally informative.
            boundary=cuts[edge-1]
            segment=np.searchsorted(boundary,z,side='right')
            sample=q[ii]
            query_segment=np.searchsorted(boundary,pos[sample],side='right')
            edges=np.r_[z.min(),boundary,z.max()+1]
            for j in np.unique(query_segment):
                sel=segment==j
                ids=ii[query_segment==j]
                loc=(val[sel].sum(0)+20*global_mean)/(sel.sum()+20)
                ratio=np.log(loc/global_mean)
                span=max(1.,edges[j+1]-edges[j])
                frac=np.clip((pos[q[ids]]-edges[j])/span,0,1)
                array[ids,:5]=np.c_[frac,np.minimum(frac,1-frac),np.full(len(ids),np.log1p(span)),
                                    np.full(len(ids),np.log1p(sel.sum())),np.full(len(ids),j/max(len(edges)-2,1))]
                for h,(l,r) in enumerate(zip(offsets[:-1],offsets[1:],strict=True)):
                    array[ids,5+h]=traits[q[ids],l:r]@ratio[l:r]
    return dest,n_splits


def fit(x,traits,offsets,g,lane,pos,y,t,q):
    output=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=40177).split(t,groups=g[t]):
        learn,cal=t[a],t[b]
        assert not np.isin(g[learn],g[np.r_[cal,q]]).any() and not np.isin(g[cal],g[q]).any()
        ix=np.r_[cal,q];views,_=local_views(traits,offsets,g,lane,pos,learn,ix)
        pred=[]
        for values in [x[ix],*[np.c_[x[ix],v] for v in views]]:
            model=tree().fit(values[:len(cal)],y[cal])
            pred.append(model.predict(values[len(cal):],raw_score=True))
        output.append(np.column_stack(pred))
    return np.stack(output,axis=1)


def run():
    f,y,_,ids,folds,conf,base,masks,solo,same=data()
    n=len(y);x,traits,off,g,lane,pos=design(f)
    paid=f[FEES].gt(0).to_numpy()
    mixed=paid[:,[1,2]].any(1)&paid[:,[0,3,4]].any(1)
    index=pd.Index(ids)
    OUT.mkdir(exist_ok=True)
    plans={}
    for tag,fold in folds.items():
        scores=np.full((len(f),2,4),np.nan)
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            with np.load(SEARCH/f'{tag}_{k}.npz') as z:
                q=index.get_indexer(z['ids'])
                np.testing.assert_array_equal(q[q<n],np.flatnonzero(fold==k))
                assert (q>=0).all() and not np.isin(g[t],g[q]).any()
            dest=OUT/f'{tag}_{k}.npz'
            if not dest.exists():
                raw=fit(x,traits,off,g,lane,pos,y,t,q)
                np.savez_compressed(dest,ids=ids[q],t=t,labels=y[t],scores=raw)
            with np.load(dest) as z:
                for key,v in [('ids',ids[q]),('t',t),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                scores[q]=z['scores']
        assert np.isfinite(scores).all()
        signed=scores*np.where(base[tag],-1.,1.)[:,None,None]
        base_score,seg,uniform,shuf=signed.mean(1).T
        applicable=same[tag]&np.isfinite(pos)
        schemes=dict(direct=seg>0,crosses_person=(seg>0)&(base_score<=0),
                     actual_only=(seg>0)&(uniform<=0)&(shuf<=0),
                     stronger_than_margin=(seg>0)&(seg-np.maximum(uniform,shuf)>conf),
                     independent_halves=(signed[:,:,1]>0).all(1)&(seg>uniform)&(seg>shuf))
        plans[tag]={k:v&applicable for k,v in schemes.items()}
    from audit_remaining_mixed_receipt_votes_n30 import populations
    original,old=populations(f,y,ids,folds,conf,base,solo,same)
    remaining=original&~old.any(1)
    assert (remaining&y).sum()==178 and (remaining&~y).sum()==1912
    plans['repeat']={k:v&plans['ordered'][k]&(base['random']==base['ordered']) for k,v in plans['random'].items()}
    report={}
    for tag,choices in plans.items():
        ref='random' if tag=='repeat' else tag
        wrong=base[ref][:n]!=y
        eligible=mixed&~base[ref]
        rows={}
        for k,v in choices.items():
            rows[k]={key:count(v[:n],a,wrong) for key,a in
                     dict(all=masks[ref]['all'],all_mixed_miss=masks[ref]['all']&eligible[:n],
                          new_orders=masks[ref]['new_orders'],original199=original,remaining178=remaining).items()}
            rows[k]['test']=int(v[n:].sum());rows[k]['mixed_test']=int((v&eligible)[n:].sum())
        report[tag]=rows
        print(tag,[(k,r['all'],r['remaining178'],r['mixed_test']) for k,r in rows.items()],flush=True)
    report['method']=('Estimate boundaries on each deck and side that maximize categorical registration profile likelihood '
                      'along cabin number. Each booking contributes one mean manifest profile per lane; no service fees '
                      'or transport outcomes determine cuts. Compare composition-based boundaries with equally spaced '
                      'quantile cells and boundaries obtained from shuffled composition on the same lane. Every option '
                      'estimates segment profiles on true registrations. Fit the outcome readout on a different order bank '
                      'from the one defining segment boundaries. Test passengers receive matched-size actual fits under both '
                      'held-order protocols. The 178 missed and 1912 originally correct controls are diagnostic only.')
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
