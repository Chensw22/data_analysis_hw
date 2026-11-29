"""Compare joint own/companion spending states with the marginals of the same fitted distribution."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,ROOT,FEES,count,tree
from coupled_service_champion_n29 import data
from paired_view_interactions_n28 import matrices

OUT=ART/'nov29_passenger_companion_charge_dependence'
REPORT=ROOT/'reports/nov23_matched_learning_curve/passenger_companion_charge_dependence.json'
FAMILIES=('retail','personal')
PAIRS=((0,0),(1,1),(0,1),(1,0))


def design(frame):
    groups=frame.PassengerId.str[:4]
    size=groups.map(groups.value_counts()).to_numpy()
    def others(fields):
        fields=np.asarray(fields)
        return pd.DataFrame(fields).groupby(groups.to_numpy()).transform('sum').to_numpy()-fields
    fees=frame[FEES].to_numpy()
    family=np.column_stack([(fees[:,[1,2]]>0).any(1),(fees[:,[0,3,4]]>0).any(1)]).astype(int)
    counts=others(family)
    peers=(counts>0).astype(int)
    missing=~np.isfinite(fees)
    other_missing=others(missing)
    reg,_,berth,party=matrices(frame)
    context=np.c_[reg,berth,party[:,:2],missing,other_missing/np.maximum(size-1,1)[:,None],
                  others(np.c_[frame.CryoSleep.eq(True),frame.CryoSleep.isna(),frame.Age.lt(13),
                               frame.Age.isna()])/np.maximum(size-1,1)[:,None]]
    assert (counts>=0).all() and not counts[size==1].any()
    return context,family,peers,size


def compute(context,own,peers,y,t,q):
    output=[]
    for i,j in PAIRS:
        # Other observable service families can influence this pair's baseline
        # incidence. Neither member of the target pair is part of its own prior.
        x=np.c_[context,own[:,1-i],peers[:,1-j]]
        prior=tree().fit(x[t],y[t]).predict(x[q],raw_score=True)
        cell=2*own[:,i]+peers[:,j]
        clf=tree().fit(np.c_[x[t],y[t]],cell[t])
        np.testing.assert_array_equal(clf.classes_,np.arange(4))
        which=np.arange(len(q));a,b=own[q,i],peers[q,j]
        logmass=[]
        for label in [False,True]:
            pairs=clf.predict_proba(np.c_[x[q],np.full(len(q),label)]).reshape(-1,2,2)
            np.testing.assert_allclose(pairs.sum((1,2)),1,rtol=1e-8)
            joint=pairs[which,a,b]
            indep=pairs.sum(2)[which,a]*pairs.sum(1)[which,b]
            logmass.extend([np.log(indep.clip(1e-10)),np.log(joint.clip(1e-10))])
        null_ind,null_joint,positive_ind,positive_joint=logmass
        output.append(np.column_stack([prior,prior+positive_ind-null_ind,prior+positive_joint-null_joint,*logmass]))
    return np.stack(output,axis=1)


def fits(context,own,peers,groups,y,part,multi,test=None):
    n=len(y)
    z=np.zeros((len(multi),len(PAIRS),7))
    for k in range(9):
        if k==8 and test is not None:
            z[n:]=test
            break
        t=np.flatnonzero((part!=k)&multi[:n])
        q=np.flatnonzero((part==k)&multi[:n]) if k<8 else n+np.flatnonzero(multi[n:])
        assert not np.intersect1d(groups[t],groups[q]).size
        z[q]=compute(context,own,peers,y,t,q)
    return z


def policies(z,multi,ref,conf):
    margin=np.where(ref,1.,-1.)*conf
    choices={'all_pairs':slice(None),'same_family':slice(0,2),'different_family':slice(2,4)}
    choices.update({'own_'+FAMILIES[i]+'_peer_'+FAMILIES[j]:slice(k,k+1) for k,(i,j) in enumerate(PAIRS)})
    out={}
    for name,sel in choices.items():
        prior,ind,joint=z[:,sel,:3].mean(1).T
        full=multi&((joint>=0)!=ref)
        cross=full&((margin+joint-ind>=0)!=ref)
        out[name+'_direct']=full
        out[name+'_product']=multi&((ind>=0)!=ref)
        out[name+'_increment']=cross
        if name=='all_pairs':out[name+'_prior_confirmed']=cross&((prior>=0)!=ref)
    return out


def evaluate(z,multi,ids,y,base,scopes,conf):
    n=len(y);wrong=base[:n]!=y
    actions=policies(z,multi,base,conf);rows={}
    scopes={**scopes,'all_multi':scopes['all']&multi[:n],'hard_multi':scopes['hard']&multi[:n]}
    for name,flag in actions.items():
        counts={s:count(flag[:n],mask,wrong) for s,mask in scopes.items()}
        counts.update(test=int(flag[n:].sum()),orders=int(len(np.unique(ids[n:][flag[n:]].astype('U4')))))
        rows[name]=counts
    score_mask=scopes['all_multi']
    odds=z[:n,:,3:]
    likelihood_gain=np.where(y[:,None],odds[:,:,3]-odds[:,:,2],odds[:,:,1]-odds[:,:,0])
    return dict(rules=rows,scopes={s:dict(size=int(m.sum()),errors=int((wrong&m).sum())) for s,m in scopes.items()},
                mean_joint_log_likelihood_gain=likelihood_gain[score_mask].mean(0).tolist())


def run():
    frame,y,g,ids,folds,conf,parent,masks,solo=data();n=len(y)
    context,own,peer,size=design(frame);groups=frame.PassengerId.str[:4].to_numpy()
    np.testing.assert_array_equal(size==1,solo)
    multi=~solo
    stats={'pair_order':['own_'+FAMILIES[i]+'_peer_'+FAMILIES[j] for i,j in PAIRS],
           'train_multi':int(multi[:n].sum()),'test_multi':int(multi[n:].sum()),'observed':{}}
    # Summaries are at the focal-passenger level; every companion excludes the
    # focal row. They describe observable co-occurrence, not its causal effect.
    for name,(i,j) in zip(stats['pair_order'],PAIRS):
        cell=2*own[:n,i]+peer[:n,j];table={}
        for label,mask in [('all_training',multi[:n]),('transported',multi[:n]&y),('stayed',multi[:n]&~y)]:
            t=np.bincount(cell[mask],minlength=4).reshape(2,2)
            table[label]=dict(counts=t.tolist(),peer_rate_given_own_zero=float(t[0,1]/t[0].sum()),
                              peer_rate_given_own_positive=float(t[1,1]/t[1].sum()))
        stats['observed'][name]=table
    saved={}
    for tag,part in folds.items():
        z=fits(context,own,peer,groups,y,part,multi,None if tag=='random' else saved['random'][n:])
        saved[tag]=z
        stats[tag]=evaluate(z,multi,ids,y,parent[tag],masks[tag],conf)
        print(tag,[(k,s['all']) for k,s in stats[tag]['rules'].items() if k.endswith('increment')],flush=True)
    candidates=[k for k in stats['random']['rules'] if 'increment' in k or 'prior_confirmed' in k]
    passing=[name for name in candidates if all(stats[tag]['rules'][name]['all']['fixed']>stats[tag]['rules'][name]['all']['harmed']
                                   for tag in folds) and stats['random']['rules'][name]['test']]
    stats['positive_in_both']=passing
    if passing:
        part=np.empty(n,int)
        for k,(_,rows) in enumerate(GroupKFold(8,shuffle=True,random_state=29237).split(g,groups=g)):
            part[rows]=k
        x=fits(context,own,peer,groups,y,part,multi,saved['random'][n:])
        saved['replication']=x;saved['replication_fold']=part
        stats['replication']=evaluate(x,multi,ids,y,parent['random'],masks['random'],conf)
        stats['replication_reference']='Frozen random-split incumbent, same labeled passengers; companion models refit with seed 29237.'
        print('replication',[(s,stats['replication']['rules'][s]['all']) for s in passing],flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,fold=folds['random'],ordered_fold=folds['ordered'],multi=multi,**saved)
    REPORT.write_text(json.dumps(stats,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
