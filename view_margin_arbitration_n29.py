"""Test continuous strengths of the four objections on independently held entire bookings."""
import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from audit_shared_failure_directions_n29 import test_consensus
from shared_view_failure_state_n29 import OUT as INPUTS
from tied_cabin_age_releases_n29 import ART, ROOT, data
from tilted_learning_paths_n29 import split_test

VIEWS = ['registration', 'charges', 'cabin', 'all_fields']
REPORT = ROOT/'reports/nov23_matched_learning_curve/view_margin_arbitration_n29.json'
PRIMARY = 'new_from_opposing_strength'


def gather(ids, y, groups, mode, fold):
    p = np.empty((len(ids),3,4))
    n = len(y)
    for k in range(9):
        q = np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
        t = np.flatnonzero(fold!=k)
        path = INPUTS/(f'{mode}_{k}.npz' if k<8 else 'test.npz')
        with np.load(path) as packet:
            for key,v in [('q',q),('t',t),('labels',y[t]),('ids',ids[q])]:
                np.testing.assert_array_equal(packet[key],v)
            assert not np.isin(groups[t],groups[q]).any()
            p[q] = packet['views']
    assert np.isfinite(p).all() and np.all((p>=0)&(p<=1))
    return p


def matrix(opinion, parent, confidence):
    sign = np.where(parent,-1.,1.)
    # Each passenger contributes a single row even though there are three paired refits.
    signed = logit(opinion.clip(.006,.994)).mean(1)*sign[:,None]
    yes = signed>0
    # Reference retains which source opposes, all 16 possible patterns, incumbent direction,
    # and incumbent confidence. This leaves only strength as the tested addition.
    code = yes.astype(int) @ (2**np.arange(4))
    base = np.c_[np.eye(16)[code],np.eye(16)[code]*parent[:,None],parent,confidence,
                 np.maximum(confidence-1,0),np.maximum(confidence-2,0),confidence*parent]
    oppose = signed.clip(0,4)
    support = (-signed).clip(0,4)
    magnitude = np.c_[oppose,np.maximum(oppose-.8,0),oppose*parent[:,None]]
    supportive = np.c_[support,np.maximum(support-.8,0),support*parent[:,None]]
    return base,magnitude,supportive,signed,code


def placebo(extra,code,rows,seed):
    # Preserve sign pattern, incumbent direction (in code), and all continuous relationships
    # between views in a swapped row. Draw no data from outside this calibration/query set.
    replacement=np.arange(len(rows))
    rng=np.random.default_rng(seed)
    for label in np.unique(code[rows]):
        subset=np.flatnonzero(code[rows]==label)
        replacement[subset]=rng.permutation(subset)
    return extra[rows[replacement]]


def readout(mat,groups,fold,parent,known,tag,y):
    base,mag,support,_,code=mat
    n=len(y); testfold=split_test(groups[n:],tag,groups[:n],fold)
    pred=np.full((len(groups),4+len(VIEWS)),np.nan)
    wrong=parent[:n]!=y
    for k in range(8):
        h=np.flatnonzero(fold==k)
        order=np.unique(groups[h])
        if tag=='random':
            order=np.random.default_rng(29890+k).permutation(order)
        blocks=np.array_split(order,4)
        tq=n+np.flatnonzero(testfold==k)
        jt=(np.searchsorted([b.max() for b in blocks[:-1]],groups[tq]) if tag=='ordered'
            else np.array([int(s)%4 for s in groups[tq]],dtype=int))
        for j,block in enumerate(blocks):
            mask=np.isin(groups[h],block)
            t=h[~mask&known[h]]
            hq=h[mask]
            tail=tq[jt==j]
            q=np.r_[hq,tail]
            assert not np.isin(groups[t],groups[q]).any()
            strata=code+16*parent
            def designs(rows,shuffled):
                sets=[base[rows],np.c_[base[rows],mag[rows]],np.c_[base[rows],mag[rows],support[rows]],
                      np.c_[base[rows],shuffled]]
                for source in range(len(VIEWS)):
                    columns=[source,source+4,source+8]
                    sets.append(np.c_[base[rows],mag[rows][:,columns]])
                return sets
            at=designs(t,placebo(mag,strata,t,29402+8*k+j))
            aq=designs(q,np.concatenate([placebo(mag,strata,hq,29463+8*k+j),
                                         placebo(mag,strata,tail,29600+8*k+j)]))
            for i,(xt,xq) in enumerate(zip(at,aq)):
                # Center and scale each feature on this training partition only.
                scale=StandardScaler().fit(xt)
                model=LogisticRegression(C=.045,solver='newton-cholesky',max_iter=200)
                model.fit(scale.transform(xt),wrong[t])
                pred[q,i]=model.decision_function(scale.transform(xq))
    assert np.isfinite(pred).all()
    return pred


def rates(flag,mask,wrong):
    a=int((flag&mask&wrong).sum())
    b=int((flag&mask&~wrong).sum())
    return [a,b]


def run():
    frame,y,g,ids,folds,confidence,base,masks,solo,tie=data()
    n=len(y); groups=frame.PassengerId.str[:4].to_numpy()
    test_hard=test_consensus(frame,y,ids)
    with np.load(ART/'nov29_nested_solo_error_pairs/aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);np.testing.assert_array_equal(z['y'],y)
        solo_core=z['shared_solo']
    report=dict(parent='Scored 82.534% cabin-basket parent 59109605; the separately scored age tie differs on eight test passengers. The all-passenger rates refer to the cabin parent; common scope also requires the tie to agree.',
        primary=PRIMARY,counts='Each paired [x,y] is [fixed,harmed]. Strength bins refer to probability assigned to the opposite class using the average logit over three base refits.',
        protocol='8 outer whole-booking folds; every source model excludes that entire fold. The second-stage classifier trains only on three of four blocks of bookings WITHIN the same outer fold and predicts the untouched fourth. Thus neither a source score nor an arbitration label for a training booking can incorporate evaluation outcomes in these new fits. Historical incumbent and cohort development reused these public training labels. Random and sequential protocols use the same people and are not independent replications.',
        controls='Same incumbent confidence, direction and 16 labeled objection patterns in every arm. Learn positive objection magnitudes, then additionally negative supporting magnitudes. Sham swaps magnitude vectors between passengers with the same incumbent direction and pattern separately in each training or query block.',
        results={})
    store={}
    for tag,fold in folds.items():
        parent=base[tag];wrong=parent[:n]!=y
        p=gather(ids,y,groups,tag,fold)
        mats=matrix(p,parent,confidence)
        pred=readout(mats,groups,fold,parent,masks[tag]['all'],tag,y)
        signs,positive,all_margins,sham=pred[:,:4].T
        signed=mats[-2];any_opp=(signed>0).any(1)
        core=np.r_[masks[tag]['hard']&tie[tag][:n],test_hard]
        scopes=dict(all=masks[tag]['all'],common=core[:n],solo_recurring=solo_core&core[:n],
                    new_orders=masks[tag]['new_orders'])
        rows={}
        tests={'opposition_signs':signs>0,'opposing_strength':positive>0,'both_strengths':all_margins>0,
               PRIMARY:(positive>0)&(signs<=0)&any_opp,
               'new_from_both_strengths':(all_margins>0)&(signs<=0)&any_opp,
               'new_from_permuted_strength':(sham>0)&(signs<=0)&any_opp,
               'opposing_strength_beats_sham':(positive>0)&(sham<=0)&any_opp}
        for j,source in enumerate(VIEWS):
            tests[f'new_from_{source}_alone']=(pred[:,4+j]>0)&(signs<=0)&(signed[:,j]>0)
        for key,fl in tests.items():
            row={s:rates(fl[:n],m,wrong) for s,m in scopes.items()}
            signed_change=fl[:n]*np.where(wrong,1,-1)
            row['all_fold_net']=[int(signed_change[masks[tag]['all']&(fold==k)].sum()) for k in range(8)]
            row['test_all']=int(fl[n:].sum());row['test_common']=int((fl[n:]&core[n:]).sum())
            rows[key]=row
        dose={}
        for j,name in enumerate(VIEWS):
            column=signed[:n,j]
            bins=np.where(column==0,0,np.digitize(column,logit([.5,.6,.75])))
            dose[name]=[rates(bins==rank,core[:n],wrong) for rank in range(4)]
        comparison={}
        for s,m in scopes.items():
            ll=pred[:n][m]
            target=wrong[m]
            comparison[s]={'population':[int(m.sum()),int(target.sum())],
                'log_loss':(np.logaddexp(0,ll)-target[:,None]*ll).mean(0).tolist(),
                'auc':[float(roc_auc_score(target,l)) for l in ll.T]}
        report['results'][tag]=dict(rules=rows,
            common_source_bins=dose,bin_order=['backs_parent_or_tie','opposite_50_to_60','60_to_75','75_plus'],
            feature_set_order=['signs','opposing_strength','both_strengths','permuted_opposing_strength',*VIEWS],metrics=comparison)
        store[tag]=pred
        print(tag,rows[PRIMARY],dose,flush=True)
    out=ART/'nov29_view_margin_arbitration'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out/'aligned.npz',ids=ids,y=y,random_fold=folds['random'],ordered_fold=folds['ordered'],**store)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
