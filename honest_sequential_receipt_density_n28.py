"""Estimate normalized class-specific receipt distributions on honest, unlabeled tree partitions."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from archive_source_harm_veto_n28 import inputs
from combine_profile_and_bill_review_n28 import flags, load_data
from foundation_support_for_mechanisms_n28 import decisions
from price_implied_deck_n26 import FEES
from repeated_archive_misses_n26 import ART, ROOT, cohort, count

OUT = ART/'nov28_honest_sequential_receipt_density'


def tied_six(versions, seven, ids, y, fold):
    output = {}
    for mode, four in versions.items():
        direction = four[:, 0]
        raw = load_data('nov28_foundation_support_for_mechanisms', ids, y, fold, mode)
        rank = load_data('nov28_exact_profile_location_rank', ids, y, fold, mode)
        views = load_data('nov28_pooled_foundation_challenge', ids, y, fold, mode)
        five = direction ^ decisions(direction, four, raw, seven)['any_tied_and_raw']
        six = five ^ flags(direction, four, seven, raw, rank[:,0], rank[:,2]>0, views)
        for name, hard in [('proposal_n28_tied_raw_crosscheck',five),('proposal_n28_profile_and_bill_review',six)]:
            a = pd.read_csv(ART/name/'submission.csv')
            np.testing.assert_array_equal(a.PassengerId,ids[len(y):])
            np.testing.assert_array_equal(a.Transported,hard[len(y):])
            assert json.loads((ROOT/'reports'/name/'followup_result.json').read_text())['score']==.82370
        output[mode] = np.c_[four,five,six]
    return output


def design(frame):
    cab = frame.Cabin.str.split('/',expand=True)
    cat = frame[['HomePlanet','Destination','CryoSleep','VIP']].copy()
    cat['deck']=cab[0]
    cat['side']=cab[2]
    group=frame.PassengerId.str[:4]
    reg=np.column_stack([pd.get_dummies(cat.astype('string').fillna('?')).to_numpy(float),
                         frame.Age.fillna(-1),pd.to_numeric(cab[1]).fillna(-1),group.map(group.value_counts())])
    return reg,frame[FEES].to_numpy(float)


def bin_receipts(amounts, train):
    bins=np.empty(amounts.shape,dtype=int)
    for j,col in enumerate(amounts.T):
        positive=col[train][col[train]>0]
        cuts=np.unique(np.quantile(positive,np.arange(1,8)/8))
        bins[:,j]=np.where(np.isnan(col),0,np.where(col==0,1,2+np.searchsorted(cuts,col)))
    return bins


def conditional_probability(x, target, y, routing, estimation, query, seed):
    # A tree can use only observed attributes to predict one bill, without seeing
    # transport labels. A separate set of bookings supplies both class histograms.
    trees=ExtraTreesClassifier(n_estimators=14,max_features=.8,min_samples_leaf=24,
                               max_depth=9,n_jobs=1,random_state=seed).fit(x[routing],target[routing])
    categories=int(target.max())+1
    output=np.zeros((len(query),2))
    for tree in trees.estimators_:
        nodes=tree.tree_.node_count
        leaf=tree.apply(x[estimation])
        qleaf=tree.apply(x[query])
        counts=np.bincount((leaf*2+y[estimation])*categories+target[estimation],
                           minlength=nodes*2*categories).reshape(nodes,2,categories)
        pooled=counts.sum(axis=1)
        base=(np.bincount(target[estimation],minlength=categories)+.5)/(len(estimation)+.5*categories)
        shared=(pooled+8*base)/(pooled.sum(1)[:,None]+8)
        for label in (0,1):
            posterior=(counts[:,label]+16*shared)/(counts[:,label].sum(1)[:,None]+16)
            np.testing.assert_allclose(posterior.sum(1),1)
            output[:,label]+=posterior[qleaf,target[query]]
    return output/len(trees.estimators_)


def classify(x,y,train,query):
    model=HistGradientBoostingClassifier(max_iter=135,max_leaf_nodes=15,l2_regularization=5,
            min_samples_leaf=32,early_stopping=False,random_state=28189)
    return model.fit(x[train],y[train]).decision_function(x[query])


def fit(reg,amounts,groups,y,train,query):
    bins=bin_receipts(amounts,train)
    history=np.log1p(np.nan_to_num(amounts,nan=-.5))
    prior=classify(reg,y,train,query)
    direct=classify(np.c_[reg,history],y,train,query)
    unique=np.unique(groups[train])
    half=np.random.default_rng(28098).permutation(unique)[::2]
    subset=np.isin(groups[train],half)
    schedules=[list(range(5)),[4,3,2,1,0]]
    output=[]
    for mode in ['independent','forward','reverse']:
        order=schedules[1 if mode=='reverse' else 0]
        log_odds=prior.copy()
        for step,j in enumerate(order):
            x=np.c_[reg,history[:,order[:step]]] if mode!='independent' and step else reg
            dist=np.mean([conditional_probability(x,bins[:,j],y,train[b],train[~b],query,
                                                  28180+j+10*k) for k,b in enumerate([subset,~subset])],axis=0)
            log_odds+=np.log(dist[:,1])-np.log(dist[:,0])
        output.append(log_odds)
    return np.column_stack([prior,direct,*output])


def run():
    frame,y,g,fold,ids,_,_,seven,versions=inputs()
    n=len(y)
    panels=tied_six(versions,seven,ids,y,fold)
    direction=panels['random'][:,0]
    known,fresh=cohort(frame.iloc[:n],y,fold)[2:]
    wrong=direction[:n]!=y
    margin=np.where(direction,1.,-1.)*abs(logit(np.median(seven[:,1:4],axis=1).clip(.003,.997)))
    reg,amounts=design(frame)
    groups=frame.PassengerId.str[:4].to_numpy()
    ordered=np.empty(n,int)
    for k,part in enumerate(np.array_split(np.unique(g),8)):ordered[np.isin(g,part)]=k
    report={}
    stored={}
    for tag,part in [('random',fold),('ordered',ordered)]:
        z=np.empty((len(ids),5))
        for k in range(9):
            if k==8 and tag=='ordered':
                z[n:]=stored['random_scores'][n:]
                continue
            t=np.flatnonzero(part!=k)
            q=np.flatnonzero(part==k) if k<8 else np.arange(n,len(ids))
            assert not np.intersect1d(groups[t],groups[q]).size
            z[q]=fit(reg,amounts,groups,y,t,q)
        joint=z[:,3:].mean(1)
        oppose=(z>=0)!=direction[:,None]
        delta=(margin+joint-z[:,2]>=0)!=direction
        common=(panels[tag]==direction[:,None]).all(1)
        flags={'direct':oppose[:,1],'independent':oppose[:,2],'joint':(joint>=0)!=direction,
               'joint_increment':delta&oppose[:,3:].all(1),
               'direct_confirmed':delta&oppose[:,1]&oppose[:,3:].all(1)}
        scopes={'all':known,'new':known&fresh,'six':known&common[:n],
                'six_and_seven':known&common[:n]&((seven[:n]>=.5)==direction[:n,None]).all(1)}
        rows={}
        for name,change in flags.items():
            rows[name]=dict(scores={key:count(change[:n],mask,wrong) for key,mask in scopes.items()},
                  accuracy=float(((direction[:n]^change[:n])==y)[known].mean()),
                  test=int(change[n:].sum()),test_six=int((change[n:]&common[n:]).sum()))
        report[tag]=dict(rows=rows,cohort={k:{'size':int(v.sum()),'errors':int((v&wrong).sum())} for k,v in scopes.items()})
        stored[tag+'_scores']=z
        print(tag,rows['joint_increment'],rows['direct_confirmed'],flush=True)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,fold=fold,ordered=ordered,y=y,**stored)
    text=json.dumps(report,indent=2)+'\n'
    (OUT/'result.json').write_text(text)
    (ROOT/'reports/nov23_matched_learning_curve/honest_sequential_receipt_density.json').write_text(text)


if __name__=='__main__':
    with threadpool_limits(2):run()
