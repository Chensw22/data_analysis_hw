"""Compare outcomes on opposite cabin sides within overlapping registration and manifest profiles."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import logit
from scipy.spatial import cKDTree
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, tree
from complementary_error_coverage_n29 import votes,load
from coupled_service_champion_n29 import ART,ROOT,data

OUT=ART/'nov29_adjusted_cabin_side_contrasts'
REPORT=ROOT/'reports/nov23_matched_learning_curve/adjusted_cabin_side_contrasts.json'
PRIMARY='side_adjustment_over_ordinary_model'


def design(frame):
    parts=frame.Cabin.str.split('/',expand=True)
    groups=frame.PassengerId.str[:4]
    side=parts[2].map({'P':0.,'S':1.}).to_numpy()
    berth=pd.to_numeric(parts[1])
    rank=berth.groupby(parts[0]).rank(pct=True).fillna(-1).to_numpy()
    cats=pd.get_dummies(pd.DataFrame({'origin':frame.HomePlanet,'sleep':frame.CryoSleep,
        'destination':frame.Destination,'vip':frame.VIP,'deck':parts[0]}).astype('string').fillna('?'),dtype=float)
    bills=frame[FEES]
    sizes=groups.map(groups.value_counts()).to_numpy()
    personal=np.c_[frame.Age.fillna(0),frame.Age.notna(),np.log1p(bills.fillna(0)),bills.gt(0)]
    peer=pd.DataFrame(personal).groupby(groups).transform('sum').to_numpy()-personal
    # No side or side-specific rank, neighbor identity or other passenger outcome is included in x.
    x=np.c_[cats,frame.Age.fillna(-1),np.log1p(bills.fillna(0)),bills.isna(),bills.gt(0),
            np.log1p(bills.sum(axis=1)),berth.fillna(-1),rank,sizes,peer/np.maximum(sizes[:,None]-1,1)]
    # Fixed placebo flips an entire booking's side together. Its field availability is unchanged.
    unique,inv=np.unique(groups,return_inverse=True)
    flip=np.random.default_rng(29908).integers(2,size=len(unique))[inv]
    fake=np.where(flip==1,1-side,side)
    return x,side,fake,sizes


def conditional_delta(x,y,rows,query,assignment,p_assign,p_label,cal,center):
    use=rows[np.isfinite(assignment[rows])]
    r=y[use]-p_label[use]
    a=assignment[use]-p_assign[use]
    den=np.maximum(a*a,.01)
    target=a*r/den
    global_effect=float((a*r).sum()/(a@a+4.))
    model=lgb.LGBMRegressor(n_estimators=65,num_leaves=9,min_child_samples=85,learning_rate=.045,
                reg_lambda=8,verbosity=-1,n_jobs=2,force_col_wise=True)
    model.fit(x[use],target,sample_weight=den)
    local_effect=model.predict(x[query],num_threads=2)
    available=np.isfinite(assignment[query])&(cal>.1)&(cal<.9)
    contrast=np.where(available,assignment[query]-cal,0.)
    scores=np.column_stack([center+contrast*global_effect,center+contrast*local_effect])
    return np.clip(scores,.003,.997),global_effect,available


def fit(x,side,fake,y,groups,t,q,solo):
    mean=tree().fit(x[t],y[t]).predict_proba(x[q])[:,1]
    direct=tree().fit(np.c_[x[t],side[t]],y[t]).predict_proba(np.c_[x[q],side[q]])[:,1]
    # The outcome and assignment residuals given to the interaction model are strictly out of booking.
    mhat=np.zeros(len(x))
    prop=np.zeros((len(x),2))
    for a,b in GroupKFold(4,shuffle=True,random_state=29197).split(t,groups=groups[t]):
        tr,held=t[a],t[b]
        assert not np.isin(groups[tr],groups[held]).any()
        mhat[held]=tree().fit(x[tr],y[tr]).predict_proba(x[held])[:,1]
        for j,field in enumerate((side,fake)):
            tr_known=tr[np.isfinite(field[tr])]
            prop[held,j]=tree().set_params(n_estimators=75,num_leaves=9).fit(x[tr_known],field[tr_known]).predict_proba(x[held])[:,1]
    scores=[mean,direct]
    extras=[]
    for j,field in enumerate((side,fake)):
        enabled=t[np.isfinite(field[t])]
        e=tree().set_params(n_estimators=75,num_leaves=9).fit(x[enabled],field[enabled]).predict_proba(x[q])[:,1]
        pred,global_eff,supported=conditional_delta(x,y,t,q,field,prop[:,j],mhat,e,mean)
        # Independent subset comparison: can multiple-person bookings alone reproduce the sign for solos?
        other=t[~solo[t]]
        secondary,_,_=conditional_delta(x,y,other,q,field,prop[:,j],mhat,e,mean)
        scores.extend([pred[:,0],pred[:,1],secondary[:,1]])
        extras.append(np.c_[e,supported,np.full(len(q),global_eff)])
    return np.column_stack(scores),np.stack(extras,axis=1)


def flags(scores,extra,parent,confidence):
    base,ordinary,global_side,local,from_groups,fake_global,fake_local,_=logit(scores.clip(.003,.997)).T
    orientation=np.where(parent,-1.,1.)
    supported=extra[:,0,1].astype(bool)
    opp=(local>=0)!=parent
    def moved(reference):
        return (local-reference)*orientation>confidence
    return {'ordinary_side_fit':((ordinary>=0)!=parent)&supported,
            'adjusted_side_fit':opp&supported,
            'homogeneous_side_fit':((global_side>=0)!=parent)&supported,
            'adjusted_vs_no_side':opp&moved(base)&supported,
            'induced_vs_average':opp&((global_side>=0)==parent)&supported,
            PRIMARY:opp&moved(ordinary)&supported,
            'transferred_from_groups':opp&moved(global_side)&((from_groups>=0)!=parent)&supported,
            'adjusted_vs_sham':opp&moved(fake_local)&supported,
            'placebo_over_ordinary':((fake_local>=0)!=parent)&((fake_local-ordinary)*orientation>confidence)&supported}


def matched_profiles(frame,size):
    parts=frame.Cabin.str.split('/',expand=True)
    deck=parts[0].fillna('?')
    strata=(deck+'/'+frame.HomePlanet.fillna('?')+'/'+frame.CryoSleep.astype('string').fillna('?')+
            '/'+frame[FEES].gt(0).any(axis=1).astype(str)+'/'+pd.Series(size==1).astype(str)).to_numpy()
    berth=pd.to_numeric(parts[1]).groupby(deck).rank(pct=True).fillna(.5).to_numpy()
    # Actual pairs must agree on the whole stratum; this distance only orders candidates inside it.
    bills=frame[FEES]
    cat=pd.get_dummies(frame[['Destination','VIP']].astype('string').fillna('?'),dtype=float)
    x=np.c_[frame.Age.fillna(32)/25,frame.Age.isna(),berth,np.log1p(bills.fillna(0))/6,
            bills.isna(),np.log1p(bills.sum(axis=1))/6,cat,1/size]
    return strata,x


def paired_orders(features,strata,groups,side,y,t,q):
    # Give each external booking at most one vote per query and side.
    result=np.zeros((len(q),3))
    for c in np.unique(strata[q]):
        loc=np.flatnonzero(strata[q]==c)
        donors=t[strata[t]==c]
        for assignment in (0,1):
            available=donors[side[donors]==assignment]
            if len(available)<4:
                continue
            tree=cKDTree(features[available])
            _,indices=tree.query(features[q[loc]],k=min(48,len(available)))
            for j,idx in zip(loc,indices,strict=True):
                rows=available[idx]
                _,first=np.unique(groups[rows],return_index=True)
                chosen=rows[np.sort(first)[:12]]
                if len(chosen)<4:
                    continue
                result[j,assignment]=(y[chosen].sum()+3)/(len(chosen)+6)
                result[j,2]+=1
    return result


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo=data()
    n=len(y); groups=frame.PassengerId.str[:4].to_numpy()
    x,side,fake,size=design(frame)
    strata,match_fields=matched_profiles(frame,size)
    np.testing.assert_array_equal(solo,size==1)
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        saved_mask=z['shared_solo']
    recurring=solo[:n]&(base['random'][:n]==base['ordered'][:n])
    for tag in folds:
        bag=load('paired_training_perturbations',tag,ids,y)
        recurring &= (masks[tag]['hard']&~votes(tag,ids,y,base[tag])[:n].any(1)&
                      ((bag[:n]>=.5)==base[tag][:n,None,None]).all((1,2)))
    np.testing.assert_array_equal(recurring,saved_mask)
    assert int((recurring&(base['random'][:n]!=y)).sum())==277
    OUT.mkdir(exist_ok=True)
    result=dict(parent='82.464% coupled-service release',
        method='Compare observed port/starboard outcomes after separately cross-fitting outcome and probability of side given origin, charges, deck, deck-wide cabin rank, age and booking manifest. Fit a regularized conditional difference to outcome residuals and side residuals. Distinct held orders provide every nuisance estimate. Test own registered side in the conditional probability; no neighbor labels, test outcomes or names.',
        controls='Ordinary classifier seeing side, constant adjusted side contrast, side-flip placebo preserving within-booking relationships, and conditional contrast estimated from multi-person training bookings only.',
        limits='Observational contrasts are predictive associations; unrecorded selection into berths may persist. For missing side or probabilities outside [.1,.9], the conditional contrast contributes zero. Full-fit test predictions and external validation predictions use different training counts. Both held-order evaluations share passengers and historical parent selection.',
        primary=PRIMARY,protocols={},natural_comparison='For each query, find up to twelve distinct training bookings on each side of the same deck, exact origin, sleep, positive-spend and solo-status cell, with similar age, service amounts, destination and longitudinal cabin rank. Require four per side; add the shrunk arm difference with the cross-fitted originating-side propensity to the side-blind baseline. A fixed per-booking random side is the control.')
    banks={}
    for mode,fold in folds.items():
        score=np.empty((len(ids),8));extra=np.empty((len(ids),2,3))
        matches=np.empty((len(ids),2,3))
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            assert not np.isin(groups[t],groups[q]).any()
            path=OUT/(f'{mode}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                s,e=fit(x,side,fake,y,groups,t,q,solo)
                np.savez_compressed(path,train=t,query=q,truth=y[t],ids=ids[q],scores=s,diagnostics=e)
            with np.load(path) as z:
                for key,a in [('train',t),('query',q),('truth',y[t]),('ids',ids[q])]:
                    np.testing.assert_array_equal(z[key],a)
                score[q]=z['scores'];extra[q]=z['diagnostics']
            match_path=OUT/(f'{mode}_match_{k}.npz' if k<8 else 'test_match.npz')
            if not match_path.exists():
                local=np.stack([paired_orders(match_fields,strata,groups,arm,y,t,q) for arm in (side,fake)],axis=1)
                np.savez_compressed(match_path,ids=ids[q],t=t,q=q,labels=y[t],comparators=local)
            with np.load(match_path) as z:
                for key,a in [('t',t),('q',q),('labels',y[t]),('ids',ids[q])]:
                    np.testing.assert_array_equal(z[key],a)
                matches[q]=z['comparators']
            print(mode,k,flush=True)
        parent=base[mode]
        wrong=parent[:n]!=y
        paid=frame.iloc[:n][FEES].gt(0).any(axis=1).to_numpy()
        scopes=dict(masks[mode],recurring_solo=recurring,recurring_solo_paid=recurring&paid,
                    recurring_solo_no_positive=recurring&~paid)
        pop={s:dict(passengers=int(m.sum()),previous_errors=int((m&wrong).sum()),
                    supported=int((m&(extra[:n,0,1]>0)).sum()),supported_wrong=int((m&wrong&(extra[:n,0,1]>0)).sum())) for s,m in scopes.items()}
        r={}
        proposals=flags(score,extra,parent,confidence)
        effects=matches[:,:,1]-matches[:,:,0]
        arms=np.column_stack([side,fake])
        available=(matches[:,:,2]==2)&np.isfinite(arms)&(extra[:,:,1]>0)
        match_p=score[:,[0]]+np.where(available,(arms-extra[:,:,0])*effects,0.)
        match_z=logit(match_p.clip(.003,.997))
        support=available[:,0]
        against=(match_z[:,0]>=0)!=parent
        proposals['natural_pairs_direct']=support&against
        proposals['natural_pairs_induced']=support&against&((score[:,0]>=.5)==parent)
        proposals['natural_pairs_increment']=support&against&((match_z[:,0]-logit(score[:,1]))*np.where(parent,-1.,1.)>confidence)
        proposals['natural_pairs_agree_with_orthogonal']=proposals['natural_pairs_increment']&((score[:,3]>=.5)!=parent)
        proposals['natural_pairs_superior_to_sham']=support&available[:,1]&against&((match_z[:,1]>=0)==parent)
        for name,flag in proposals.items():
            row={}
            for s,m in scopes.items():
                a=int((flag[:n]&m&wrong).sum());b=int((flag[:n]&m&~wrong).sum())
                row[s]=dict(fixed=a,harmed=b,net=a-b)
            signed=flag[:n]*np.where(wrong,1,-1)
            row['net_per_fold']=[int(signed[masks[mode]['all']&(fold==k)].sum()) for k in range(8)]
            row['test_changes']=int(flag[n:].sum())
            r[name]=row
        known=np.isfinite(side[:n])
        propensity_error=float(np.square(extra[:n,0,0][known]-side[:n][known]).mean())
        result['protocols'][mode]=dict(population=pop,rules=r,propensity_brier=propensity_error,
                 mean_training_adjusted_side_contrast=float(extra[:n,0,2].mean()),
                 standalone_accuracy=((score[:n]>=.5)==y[:,None]).mean(0).tolist())
        result['protocols'][mode]['natural_pair_coverage']={s:dict(passengers=int((m&support[:n]).sum()),
               errors=int((m&wrong&support[:n]).sum())) for s,m in scopes.items()}
        banks[mode]=score;banks[mode+'_details']=extra;banks[mode+'_matched_arms']=matches
        print(mode,pop['recurring_solo'],r[PRIMARY]['all'],r[PRIMARY]['recurring_solo'],flush=True)
    np.testing.assert_array_equal(banks['random'][n:],banks['ordered'][n:])
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,recurring_solo=recurring,random_fold=folds['random'],
                        ordered_fold=folds['ordered'],random_parent=base['random'],ordered_parent=base['ordered'],**banks)
    REPORT.write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
