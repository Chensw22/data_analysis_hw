"""Compute the best possible deterministic decisions from visible fields in the fixed error cohorts."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES,ROOT,count
from broad_repair_frontier_n30 import OUT as FRONTIER
from four_tied_releases_n30 import data
from route_consensus_age_receipt_n30 import membership


def profiles(f):
    fields=['HomePlanet','Destination','VIP','CryoSleep','Age',*FEES]
    full=f[fields].copy()
    coarse=full.copy()
    coarse['Age']=np.digitize(f.Age.fillna(-1),[0,13,18,30,50,65])
    for k in FEES:
        coarse[k]=np.where(full[k].isna(),-1,np.digitize(full[k],[1,250,1000,2500]))
    return tuple(v.groupby(fields,dropna=False,sort=False).ngroup().to_numpy(int) for v in [coarse,full])


def oracle(key,wrong,group):
    tab=pd.DataFrame(dict(key=key,wrong=wrong,group=group))
    support=tab.groupby('key').wrong.agg(['sum','size'])
    fit=tab.join(support,on='key')
    direction=(2*fit['sum']>fit['size']).to_numpy()
    mixed=(fit['sum']<fit['size'])&(fit['sum']>0)
    apart=tab.groupby(['key','group']).wrong.agg(['sum','size'])
    apart.columns=['own_wrong','own_rows']
    fit=fit.join(apart,on=['key','group'])
    different_correct=fit['size']-fit['sum']-(fit['own_rows']-fit['own_wrong'])>0
    gain=count(direction,np.ones(len(key),bool),wrong)
    return dict(rows=len(key),errors=int(wrong.sum()),profiles=len(support),unique_rows=int((fit['size']==1).sum()),
                minimum_still_wrong=int(np.minimum(support['sum'],support['size']-support['sum']).sum()),
                max_net_correction=gain['fixed']-gain['harmed'],oracle_corrections=gain,
                errors_with_identical_correct_row=int((mixed.to_numpy()&wrong).sum()),
                errors_with_identical_correct_other_order=int((different_correct.to_numpy()&wrong).sum()),
                oracle_net_from_singletons=int((wrong&(fit['size']==1).to_numpy()).sum()))


def lookup(keys,wrong,t,q):
    mean=(wrong[t].sum()+1)/(len(t)+2)
    p=np.full(len(q),mean)
    for field in keys:
        size=field.max()+1
        total=np.bincount(field[t],minlength=size)
        bad=np.bincount(field[t],weights=wrong[t],minlength=size)
        p=(bad[field[q]]+6*p)/(total[field[q]]+6)
    return p>.5


def run():
    f,y,g,ids,folds,_,base,_,_,_=data()
    n=len(y);groups=f.PassengerId.str[:4].to_numpy()
    with np.load(FRONTIER/'aligned.npz') as z:
        for k,v in [('ids',ids),('y',y),('b',base['random'])]:np.testing.assert_array_equal(z[k],v)
        scope=z['scope']&~z['any']
    b=base['random'];wrong=b[:n]!=y
    fee=f[FEES].gt(0).to_numpy()
    zero=~fee.any(1)&b&scope
    mixed=fee[:,[1,2]].any(1)&fee[:,[0,3,4]].any(1)&~b&scope
    earth=f.HomePlanet.eq('Earth').to_numpy()&zero
    earth_sleep=earth&f.CryoSleep.eq(True).to_numpy()
    both=profiles(f)
    partitions=dict(folds)
    seed=63299;other=np.empty(n,int)
    for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):other[h]=k
    partitions[str(seed)]=other
    report={}
    for name,zone in dict(zero=zero,earth_zero=earth,earth_sleep=earth_sleep,mixed=mixed).items():
        local=zone[:n]
        row={key:oracle(code[:n][local],wrong[local],groups[:n][local]) for key,code in zip(['coarse','exact'],both,strict=True)}
        row['held_out']={}
        votes=[]
        for tag,fold in partitions.items():
            tfold=membership(groups[n:],tag,g,fold)
            v=np.zeros(len(f),bool)
            for k in range(8):
                t=np.flatnonzero(local&(fold!=k))
                q=np.r_[np.flatnonzero(local&(fold==k)),n+np.flatnonzero(zone[n:]&(tfold==k))]
                assert not np.isin(groups[t],groups[q]).any()
                v[q]=lookup(both,wrong,t,q)
            row['held_out'][tag]=dict(**count(v[:n],local,wrong),test=int(v[n:].sum()))
            votes.append(v)
        repeated=np.sum(votes,axis=0)>=2
        row['two_of_three']=dict(**count(repeated[:n],local,wrong),test=int(repeated[n:].sum()))
        assert row['exact']['max_net_correction']==int(wrong[local].sum())-row['exact']['minimum_still_wrong']
        report[name]=row
        print(name,row['exact'],row['two_of_three'],flush=True)
    report['method']=('Group historical passengers by exact recorded age, all five fees including missing amounts, '
                      'sleep, VIP, origin and destination; no cabin, order ID or name. The optimistically best possible '
                      'label per fixed signature is scored on its own passengers. Equal cells use the incumbent decision. '
                      'This is an in-sample bound for deterministic field-only classifiers within each fixed scope; '
                      'additional features and different populations can change it. Separately estimate error rates by '
                      'coarse then exact signatures with a six-passenger empirical prior, on other bookings only. '
                      'Three booking protocols include a new random partition. Each model changes only its registered scope.')
    (ROOT/'reports/nov23_matched_learning_curve/observable_limit_in_earth_sleepers_n30.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):run()
