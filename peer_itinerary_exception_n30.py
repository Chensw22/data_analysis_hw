"""Measure whether peers' sleep and itinerary combinations find transported dominant-service exceptions."""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES,ROOT,count,tree
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

REPORT=ROOT/'reports/nov23_matched_learning_curve/peer_itinerary_exception_n30.json'


def itinerary(frame):
    group=frame.PassengerId.str[:4].to_numpy()
    own=frame[['HomePlanet','Destination','CryoSleep']].astype('string').fillna('?')
    codes=[pd.factorize(own[col],sort=True)[0] for col in own]
    home,dest,sleep=codes
    n_home,n_dest,n_sleep=[c.max()+1 for c in codes]
    route=home*n_dest+dest
    size=pd.Series(group).map(pd.Series(group).value_counts()).to_numpy()
    def aggregate(indicator):
        own_state=indicator.astype(float)
        return (pd.DataFrame(own_state).groupby(group).transform('sum').to_numpy()-own_state)/np.maximum(size-1,1)[:,None]
    routes=aggregate(np.eye(n_home*n_dest)[route])
    sleeps=aggregate(np.eye(n_sleep)[sleep])
    joint=aggregate(np.eye(n_home*n_dest*n_sleep)[route*n_sleep+sleep])
    # Relative agreement is computed from each focal passenger's own route.
    next_state=joint.reshape(-1,n_home,n_dest,n_sleep)
    rows=np.arange(len(group))
    matching_both=next_state[rows,home,dest]
    only_home=next_state[rows,home].sum(1)-matching_both
    only_destination=next_state[rows,:,dest].sum(1)-matching_both
    neither=sleeps-matching_both-only_home-only_destination
    real=np.c_[joint,matching_both,only_home,only_destination,neither]
    marginal=np.c_[routes,sleeps,routes[rows,route]]
    return group,size,own,marginal,real


def shuffled_peers(rows,group,size,own,dominant):
    # Donor party summaries are drawn from a distinct booking at the same
    # group size, preferring the same focal origin, sleep, dominant service,
    # and destination. Only covariates from the same fold side are used.
    rng=np.random.default_rng(30079)
    sleep=own.CryoSleep.to_numpy();home=own.HomePlanet.to_numpy();dest=own.Destination.to_numpy()
    assigned=np.full(len(rows),-1)
    # Drop low-support conditions successively; match group size throughout.
    features=[size,home,sleep,dominant,dest]
    for dims in (5,4,3,2,1):
        keys=pd.DataFrame({str(j):fields[rows] for j,fields in enumerate(features[:dims])})
        for members in keys.groupby(list(keys.columns),sort=True).indices.values():
            queries=members[assigned[members]<0]
            if not len(queries):continue
            for j in queries:
                pool=members[group[rows[members]]!=group[rows[j]]]
                if len(pool):assigned[j]=rng.choice(pool)
    valid=assigned>=0
    assert (group[rows[valid]]!=group[rows[assigned[valid]]]).all()
    return np.where(valid,rows[assigned.clip(min=0)],rows),valid


def models(x,marg,joint,g,size,own,dominant,y,t,q):
    # A separate permutation on each outer side prevents reused labels and
    # keeps the same training and evaluation protocol for the sham.
    tr,valid_t=shuffled_peers(t,g,size,own,dominant)
    ask,valid_q=shuffled_peers(q,g,size,own,dominant)
    arrays=[(x[t],x[q]),(np.c_[x[t],marg[t]],np.c_[x[q],marg[q]]),
            (np.c_[x[t],marg[t],joint[t]],np.c_[x[q],marg[q],joint[q]]),
            (np.c_[x[t],marg[tr]*valid_t[:,None],joint[tr]*valid_t[:,None]],
             np.c_[x[q],marg[ask]*valid_q[:,None],joint[ask]*valid_q[:,None]])]
    result=[]
    for xt,xq in arrays:
        clf=tree().set_params(n_estimators=160,num_leaves=11,min_child_samples=38)
        result.append(clf.fit(xt,y[t]).predict(xq,raw_score=True))
    return np.column_stack(result),int((~valid_q).sum())


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo,agree=data();n=len(y)
    group,size,own,marg,joint=itinerary(frame)
    reg,bills,berth,party=matrices(frame)
    x=np.c_[reg,bills,berth,party[:,:2]]
    amounts=frame[FEES].fillna(0).to_numpy()
    maximum=amounts.max(1)
    personal_max=amounts[:,[0,3,4]].max(1)
    other_max=amounts[:,[1,2]].max(1)
    domain=(personal_max>0)&(personal_max>other_max)
    ambiguous=(personal_max>0)&(personal_max==other_max)
    dominant=amounts.argmax(1)
    # Third partition repeats model training, while the original random parent
    # remains fixed. Results across partitions reuse the same passenger labels.
    extra=np.empty(n,int)
    for k,(_,q) in enumerate(GroupKFold(8,shuffle=True,random_state=30079).split(g,groups=g)):extra[q]=k
    folds={**folds,'extra_30079':extra}
    output={'domains':{},'positive_cross_family_ties_excluded':int(ambiguous.sum()),'method':
         'Unanimous negative decisions, positive RoomService/Spa/VRDeck maximum strictly greater than FoodCourt/ShoppingMall. Ties among the three personal services remain eligible. Hold and train entire bookings separately. Solos cannot supply peer evidence.'}
    tracked={}
    full_test=None
    for tag,part in folds.items():
        ref_tag='random' if tag=='extra_30079' else tag
        parent=base[ref_tag]
        scope=domain&~solo&agree[ref_tag]&~parent
        full_scope=domain&agree[ref_tag]&~parent
        z=np.zeros((len(ids),4));unmatched=0
        for k in range(9):
            if k==8 and full_test is not None:
                z[n:]=full_test;continue
            t=np.flatnonzero((part!=k)&domain[:n]&~solo[:n])
            q=np.flatnonzero((part==k)&domain[:n]&~solo[:n]) if k<8 else n+np.flatnonzero(domain[n:]&~solo[n:])
            assert not np.isin(group[t],group[q]).any()
            z[q],missing=models(x,marg,joint,group,size,own,dominant,y,t,q);unmatched+=missing
        if full_test is None:full_test=z[n:].copy()
        raw,margin,interaction,sham=z.T
        real_vote=scope&(interaction>=0)
        adds=real_vote&(interaction-raw>confidence)
        matched=adds&(interaction-sham>confidence)
        joint_only=matched&(interaction-margin>confidence)
        actions={'own_only':scope&(raw>=0),'marginal_exposure':scope&(margin>=0),'real_joint':real_vote,
                 'shuffled_joint':scope&(sham>=0),'opposes_only_with_real_peers':real_vote&(raw<0)&(sham<0),
                 'adds_to_own':adds,'adds_to_own_and_sham':matched,
                 'also_exceeds_marginals':joint_only}
        known=masks[ref_tag]['all']
        scopes={'all_comparable':known,'all_target_including_solo':known&full_scope[:n],
                'target_with_peer':known&scope[:n],'shared_with_older_models':masks[ref_tag]['hard']&scope[:n],
                'new_orders':masks[ref_tag]['new_orders']&scope[:n],
                'max_at_least_1000':known&scope[:n]&(maximum[:n]>=1000),
                'two_person_orders':known&scope[:n]&(size[:n]==2)}
        wrong=parent[:n]!=y
        stats={}
        for name,act in actions.items():
            signed=act[:n]*np.where(wrong,1,-1)
            details={key:count(act[:n],mask,wrong) for key,mask in scopes.items()}
            details['test']=int(act[n:].sum());details['test_unique_bookings']=int(len(np.unique(group[n:][act[n:]])))
            details['net_by_fold']=[int(signed[known&(part==k)].sum()) for k in range(8)]
            stats[name]=details
        tracked[tag]=(actions,known&scope[:n],wrong)
        output['domains'][tag]=dict(population={s:dict(passengers=int(m.sum()),errors=int((m&wrong).sum())) for s,m in scopes.items()},
            test_target_including_solo=int(full_scope[n:].sum()),test_target_with_peers=int(scope[n:].sum()),
            unavailable_sham_for_evaluated_multis=unmatched,rules=stats)
        print(tag,[(name,stats[name]['target_with_peer'],stats[name]['test']) for name in actions],flush=True)
    # Each passenger is counted once across runs; compare only people eligible
    # under all protocols. Validation folds reuse the same underlying labels.
    comparable=np.logical_and.reduce([v[1] for v in tracked.values()])
    wrong=tracked['random'][2]
    assert all((w[comparable]==wrong[comparable]).all() for _,_,w in tracked.values())
    repeated={}
    for key in tracked['random'][0]:
        votes=np.column_stack([v[0][key][:n] for v in tracked.values()]).sum(1)
        repeated[key]={label:count(votes>=k,comparable,wrong)
                       for k,label in [(1,'any_once'),(2,'two_or_more'),(3,'all_three')]}
    output['deduplicated_on_common_population']=dict(passengers=int(comparable.sum()),errors=int((comparable&wrong).sum()),rules=repeated)
    REPORT.write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
