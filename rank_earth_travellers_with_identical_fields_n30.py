"""Rank cross-booking twins using only cabin and companion differences, then recover absolute risks."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART,FEES,ROOT,count,tree
from crossfit_pairwise_manifest_evidence_n30 import OUT as FOLDS
from earth_zero_route_side_surfaces_n30 import linear_basis,product
from observable_limit_in_earth_sleepers_n30 import profiles
from paired_view_interactions_n28 import matrices
from tabicl_pair_evidence_n30 import OUT as ARCHIVE,TAGS

OUT=ART/'nov30_rank_earth_travellers_with_identical_fields'
REPORT=ROOT/'reports/nov23_matched_learning_curve/rank_earth_travellers_with_identical_fields_n30.json'


def twins(rows,key,g,y):
    pairs=[];weights=[]
    for cell in np.unique(key[rows]):
        members=rows[key[rows]==cell]
        pos=members[y[members]];neg=members[~y[members]]
        a,b=np.nonzero(g[pos,None]!=g[neg])
        if len(a):
            pairs.append(np.column_stack([pos[a],neg[b]]))
            weights.extend(np.full(len(a),len(members)/len(a)))
    if not pairs:return np.empty((0,2),int),np.empty(0)
    return np.vstack(pairs),np.array(weights)


def restore(scores,prior,coarse,exact,y,bank,q):
    # The continuous prior varies within a coarse cell. Correct its mean odds on
    # separate labelled bookings, then repeat with stronger shrinkage for exact matches.
    rows=np.r_[bank,q];prediction=scores[rows]+prior[rows]
    for field,shrink in [(coarse,16),(exact,8)]:
        delta=np.zeros(field.max()+1);cnt=np.bincount(field[bank],minlength=len(delta))
        # Solve the score equation for a penalized cell intercept.
        for _ in range(6):
            p=expit(prediction[:len(bank)]+delta[field[bank]])
            num=np.bincount(field[bank],weights=y[bank]-p,minlength=len(delta))-shrink*.25*delta
            den=np.bincount(field[bank],weights=p*(1-p),minlength=len(delta))+shrink*.25
            delta+=np.clip(num/den,-1.,1.)
        prediction+=np.where(cnt[field[rows]]>0,delta[field[rows]],0)
    return prediction[len(bank):]


def run():
    f=pd.concat([pd.read_csv(ROOT/'data/raw'/v) for v in ('train.csv','test.csv')],ignore_index=True)
    with np.load(ARCHIVE/'reference.npz') as z:
        ids=z['ids'];y=z['y'];b=z['incumbent'];elig=z['eligible'];conf=z['conf'];known=z['all'];later=z['later']
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    n=len(y);idx=pd.Index(ids);g=f.PassengerId.str[:4].to_numpy()
    with np.load(ART/'nov30_broad_repair_frontier/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);hard=z['scope']&~z['any']
    pop=f.HomePlanet.eq('Earth').to_numpy()&~f[FEES].gt(0).any(axis=1).to_numpy()
    reg,bills,berth,party=matrices(f)
    key0,key1=profiles(f);personal=np.c_[reg,bills]
    cabin=f.Cabin.str.split('/',expand=True);lane=cabin[0]+cabin[2];num=pd.to_numeric(cabin[1])
    pos=linear_basis(((num+.5)/(num.groupby(lane).transform('max')+1)).to_numpy(),np.linspace(0,1,7))
    side=pd.get_dummies(cabin[2].fillna('?'),dtype=float).to_numpy()
    route=pd.get_dummies(f.Destination.fillna('?'),dtype=float).to_numpy()
    rest=np.c_[berth,party,pos,product(pos,side),product(side,route),product(party,side),product(party,route)]
    OUT.mkdir(exist_ok=True);plans={};pair_quality={}
    for tag in TAGS:
        estimates=np.full((len(ids),4),np.nan);fold_pairs=[]
        for k in range(8):
            with np.load(FOLDS/f'{tag}_{k}.npz') as z:
                t=z['t'];q=idx.get_indexer(z['ids'])
                np.testing.assert_array_equal(z['labels'],y[t])
            t=t[pop[t]];q=q[pop[q]];scores=[]
            assert not np.isin(g[t],g[q]).any()
            for learn,cal in GroupKFold(2,shuffle=True,random_state=59311).split(t,groups=g[t]):
                grow=t[learn];bank=t[cal]
                p=tree().fit(personal[grow],y[grow]).predict(personal,raw_score=True)
                direct=tree().fit(np.c_[personal[grow],rest[grow]],y[grow]).predict(np.c_[personal[q],rest[q]],raw_score=True)
                candidate=[restore(np.zeros(len(ids)),p,key0,key1,y,bank,q),direct]
                for field in [key0,key1]:
                    pairs,w=twins(grow,field,g,y);a,c=pairs.T
                    dif=rest[a]-rest[c]
                    model=LogisticRegression(C=.25,fit_intercept=False,solver='liblinear')
                    model.fit(np.vstack([dif,-dif]),np.repeat([1,0],len(a)),sample_weight=np.tile(w/2,2))
                    rank=model.decision_function(rest)
                    rank-=np.mean(rank[grow])
                    candidate.append(restore(rank,p,key0,key1,y,bank,q))
                scores.append(np.column_stack(candidate))
            estimates[q]=np.mean(scores,axis=0)
            pairs,_=twins(q[q<n],key1,g,y)
            if len(pairs):fold_pairs.append(pairs)
        assert np.isfinite(estimates[pop]).all()
        a,c=np.vstack(fold_pairs).T
        diff=estimates[a]-estimates[c]
        pair_quality[tag]=dict(discordant_pairs=len(a),ranking=((diff>1e-10)+.5*(np.abs(diff)<=1e-10)).mean(0).tolist())
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=estimates,pop=pop)
        personal_only,direct,coarse,exact=(estimates*np.where(b,-1.,1.)[:,None]).T
        flags=dict(exact=exact>0,coarse=coarse>0,agreement=(exact>0)&(coarse>0),
                   match_only=(exact>0)&(coarse>0)&(personal_only<=0), corroborated=(exact>0)&(direct>0),
                   matched_shift=(exact>0)&(np.minimum(coarse,exact)-personal_only>conf))
        plans[tag]={k:elig&pop&v for k,v in flags.items()}
    banks=list(plans.values())
    plans['majority']={k:np.stack([v[k] for v in banks]).sum(0)>=2 for k in banks[0]}
    def measure(v):
        wrong=y!=b[:n]
        return dict(all=count(v[:n],known,wrong),later=count(v[:n],later,wrong),hard=count(v[:n],hard[:n],wrong),
                    test=int(v[n:].sum()),hard_test=int((v&hard)[n:].sum()))
    result={tag:{k:measure(v) for k,v in vals.items()} for tag,vals in plans.items()}
    result.update(held_pair_ranking=pair_quality,method='Use contrasts between transported and nontransported passengers '
                  'of different bookings matched on either exact age, sleep, route, VIP and fee records or their coarse '
                  'signature. Estimate conditional ranking from cabin and companion differences, then calibrate log odds '
                  'in disjoint bookings. Held twin ranking is computed inside each outer fold.')
    REPORT.write_text(json.dumps(result,indent=2)+'\n')
    print(pair_quality,result['majority'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):run()
