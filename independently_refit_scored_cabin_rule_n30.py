"""Recheck the eighth scored cabin rule under two new booking assignments without changing its hypothesis."""
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from export_broad_cabin_placebo_check_n30 import NAME as RELEASE, PARENT, proposals
from map_release_and_protocol_disagreement_n30 import OUT as DISPUTE
from paired_view_interactions_n28 import matrices
from posterior_cabin_segments_n30 import geometry,fit
from replicate_spatial_partition_evidence_n30 import OUT as ARCHIVE
from route_consensus_age_receipt_n30 import membership

OUT=ART/'nov30_independently_refit_scored_cabin_rule'
REPORT=ROOT/'reports/nov23_matched_learning_curve/independently_refit_scored_cabin_rule_n30.json'
SEEDS=(67679,67709)


def run():
    with np.load(DISPUTE/'aligned.npz') as z:
        ids,y,ref,known,later=[z[k] for k in ('ids','y','reference','known','later')]
        common=z['historical_quiet']|z['other_common']
    n=len(y);wrong=y!=ref[:n]
    with np.load(ARCHIVE/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        old=z['votes'][:,2];original=proposals(old)
    files={}
    for name in (PARENT,RELEASE):
        manifest=json.loads((ROOT/'reports'/name/'manifest.json').read_text())
        path=ART/name/'submission.csv'
        digest=hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest==manifest['sha256']
        data=pd.read_csv(path)
        np.testing.assert_array_equal(data.PassengerId,ids[n:])
        files[name]=data.Transported.to_numpy(bool)
    np.testing.assert_array_equal(files[PARENT],ref[n:])
    np.testing.assert_array_equal(files[RELEASE]!=files[PARENT],original[n:])
    assert original[n:].sum()==23
    frame=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    group=frame.PassengerId.str[:4].to_numpy()
    lane,address,sham=geometry(frame)
    reg,bills,berth,party=matrices(frame)
    x=np.c_[reg,bills,party,pd.get_dummies(lane,dtype=float)];full=np.c_[x,berth]
    amounts=frame[FEES].gt(0).to_numpy()
    kind=amounts[:,[1,2]].any(1).astype(int)+2*amounts[:,[0,3,4]].any(1)
    active=common&(lane!='?')
    OUT.mkdir(exist_ok=True)
    extra=[]
    for seed in SEEDS:
        fold=np.empty(n,int)
        for k,(_,h) in enumerate(GroupKFold(8,shuffle=True,random_state=seed).split(group[:n],groups=group[:n])):fold[h]=k
        tf=membership(group[n:],str(seed),group[:n],fold)
        choice=np.zeros(len(ids),bool)
        for k in range(8):
            t=np.flatnonzero(fold!=k);q=np.r_[np.flatnonzero(fold==k),n+np.flatnonzero(tf==k)]
            assert not np.isin(group[t],group[q]).any()
            path=OUT/f'{seed}_{k}.npz'
            if not path.exists():
                scores=fit(x,full,lane,address,sham,kind,group,y,t,q)
                np.savez_compressed(path,ids=ids[q],t=t,labels=y[t],scores=scores)
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw,_,fake,real,_,_= (z['scores'].mean(0)*np.where(ref[q],-1.,1.)[:,None]).T
                choice[q]=active[q]&(real>0)&(fake<=0)&(raw<=0)
        extra.append(choice)
        print(seed,count(choice[:n],known,wrong),int(choice[n:].sum()),flush=True)
    physical=np.searchsorted(np.unique(group[:n]),group[:n])>=len(np.unique(group[:n]))//2
    def tally(v):
        return {k:count(v[:n],mask,wrong) for k,mask in dict(all=known,earlier=known&~later,later=later,
                lower_booking_ids=known&~physical,higher_booking_ids=known&physical).items()}|dict(test=int(v[n:].sum()))
    overlaps={str(s):tally(original&v) for s,v in zip(SEEDS,extra,strict=True)}
    report=dict(original=tally(original),new_individual={str(s):tally(v) for s,v in zip(SEEDS,extra,strict=True)},
                original_reconfirmed=overlaps,original_and_either=tally(original&(extra[0]|extra[1])),
                original_and_both=tally(original&extra[0]&extra[1]),
                method='After the score was available, freeze the previously uploaded 23-change vector and repeat the '
                       'unchanged base, real-location and permuted-location fits on two new whole-booking assignments. '
                       'Verify the exact parent and submitted CSV. Report individual fits and intersections without using '
                       'the public score as a passenger label. Earlier/later denotes historical development membership. '
                       'Lower/higher booking IDs is a distinct half split by unique order IDs.')
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,reference=ref,original=original,extra=np.stack(extra))
    REPORT.write_text(json.dumps(report,indent=2)+'\n')
    print(report,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
