"""Replicate the collaboration of within-profile age and whole-receipt density on historically unanimous decisions."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count
from audit_shared_failure_directions_n29 import test_consensus
from cabin_basket_champion_n29 import NAME as PARENT,source
from corroborate_spending_exception_models_n30 import read
from joint_receipt_kernel_density_n30 import fit as fit_receipt
from matched_age_response_surface_n30 import design,fit as fit_age
from paired_view_interactions_n28 import matrices
from remaining_shared_misses_after_panels_n29 import repeated_objections
from tied_cabin_age_releases_n29 import data
from verify_zero_receipt_density_n29 import sha256,validate_submission,write

NAME='proposal_n30_consensus_age_receipt'
SEEDS=(30071,30433)


def edit(age,receipt,b,conf,eligible):
    sign=np.where(b,-1.,1.)
    prior,actual=age[:,:2].T*sign
    independent,joint=receipt.mean(1).T*sign
    return eligible&(actual>0)&(actual>prior)&(joint>0)&(joint>independent)&(actual-prior+joint-independent>conf)


def replay(packet):
    p=packet['parent']
    flip=edit(packet['age'],packet['receipt'],p>=.5,packet['conf'],packet['eligible'])
    return np.where(flip,np.where(p==.5,np.nextafter(.5,0),1-p),p)


def run():
    f,y,g,ids,folds,conf,bases,masks,solo,same=data()
    n=len(y)
    age_known=f.Age.notna().to_numpy()
    hard=test_consensus(f,y,ids)
    core,rep=repeated_objections(f,y,ids,folds,conf,bases,masks,solo,same)
    quiet=core&~rep.any(1)
    p,parent,digest=source(PARENT,f.iloc[n:])
    np.testing.assert_array_equal(parent,bases['random'][n:])
    eligible_test=hard & age_known[n:] & same['random'][n:]
    results={}
    def assess(aa,rr,tag):
        b=bases[tag][:n];active=masks[tag]['hard']&age_known[:n]&same[tag][:n]
        flag=edit(aa,rr,b,conf[:n],active)
        row={s:count(flag,m,b!=y) for s,m in dict(masks[tag],unreached=quiet).items()}
        row['accuracy']=float(((b^flag)==y)[masks[tag]['all']].mean())
        return row
    for tag,fold in folds.items():
        a,r=[read(tag,fold,ids,folder,'scores',np.ones(len(f),bool)) for folder in
             ('nov30_matched_age_response_surface','nov30_joint_receipt_kernel_density')]
        results[tag]=assess(a[:n],r[:n],tag)
        if tag=='random': aa,rr=a[n:],r[n:]
        else:
            np.testing.assert_array_equal(a[n:],aa)
            np.testing.assert_array_equal(r[n:],rr)
    flag=edit(aa,rr,parent,conf[n:],eligible_test)
    n_edits=int(flag.sum())
    print('test',n_edits,[(tag,v['all'],v['unreached']) for tag,v in results.items()],flush=True)
    x,age,cell,main,varying,dom=design(f)
    groups=f.PassengerId.str[:4].to_numpy()
    reg,_,berth,party=matrices(f)
    features=np.c_[reg,berth,party]
    fees=np.log1p(f[FEES].to_numpy())
    work=ART/'nov30_consensus_age_receipt_replication';work.mkdir(exist_ok=True)
    for seed in SEEDS:
        a=np.zeros((n,4));r=np.zeros((n,2,2))
        for k,(t,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(g,groups=g)):
            q=h[masks['random']['hard'][h]&age_known[h]&same['random'][h]]
            cache=work/f'{seed}_{k}.npz'
            if not cache.exists():
                av=fit_age(x,age,cell,main,varying,y,groups,t,q)
                rv=fit_receipt(features,fees,y,groups,t,q)
                np.savez_compressed(cache,t=t,ids=ids[q],labels=y[t],a=av,r=rv)
            with np.load(cache) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],v)
                a[q],r[q]=z['a'],z['r']
        results[str(seed)]=assess(a,r,'random')
        print(seed,results[str(seed)]['all'],results[str(seed)]['unreached'],flush=True)
    report=dict(results=results,test_changes=n_edits,scope='Both 82.534% releases and historical consensus agree; age observed. Both the conditional age term and intact receipt oppose the incumbent and increase adverse log odds, jointly exceeding the incumbent confidence proxy.',
                limitation='The two additional fits use the same training passengers, reference decisions and consensus mask; these are retraining checks, not new labels.')
    write(ROOT/'reports/nov23_matched_learning_curve/consensus_age_receipt_replication_n30.json',report)
    extra=[results[str(seed)]['all'] for seed in SEEDS]
    if not n_edits or sum(z['fixed']-z['harmed'] for z in extra)<=0:
        return
    dst=ART/NAME;dst.mkdir(exist_ok=True)
    packet=dict(parent=p,ids=ids[n:],age=aa,receipt=rr,conf=conf[n:],eligible=eligible_test)
    model=dst/'inputs.npz'
    np.savez_compressed(model,**packet)
    prediction=replay(packet)
    with np.load(model) as z:again=replay(z)
    np.testing.assert_array_equal(prediction,again)
    np.testing.assert_array_equal(prediction>=.5,parent^flag)
    csv=dst/'submission.csv'
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=prediction>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=prediction,reload_probability=again)).to_csv(dst/'test_probabilities.csv',index=False)
    check=validate_submission(csv,ROOT/'data/raw/test.csv')
    assert not any(json.loads(v.read_text()).get('file_sha256')==check['sha256'] for v in (ROOT/'reports').glob('*/online_attempts/*.json'))
    version=NAME.removeprefix('proposal_')
    for folder in (dst,ROOT/'reports'/NAME):
        write(folder/'manifest.json',dict(**check,version=version,training_rows=n,parents={PARENT:digest},
              model_sha256=sha256(model),changed=n_edits,reload_difference=0))
        write(folder/'selection.json',dict(version=version,**report))
    print(check,flush=True)


if __name__=='__main__':
    with threadpool_limits(2):
        run()
