"""Separate stable model differences from shared response to deletion of the same intact training bookings."""
import json
from itertools import combinations

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import ART, ROOT, data
from paired_view_interactions_n28 import matrices
from tilted_learning_paths_n29 import split_test

OUT = ART/'nov29_paired_training_perturbations'
HISTORY = ART/'nov27_crossed_booking_bagging'
REPORT = ROOT/'reports/nov23_matched_learning_curve/paired_training_perturbations.json'
PRIMARY = 'added_by_synchronized_training_changes'


def model_inputs(frame):
    x = np.ascontiguousarray(np.column_stack(matrices(frame)))
    rng = np.random.default_rng(29816)
    # The random nonlinear basis is fixed across all fits, including the full test fits.
    basis = x @ rng.normal(0,.34,(x.shape[1],96))
    phi = np.column_stack([x,np.cos(basis),np.sin(basis)])
    assert np.isfinite(phi).all()
    return x,phi


def add_models(x,phi,y,groups,ids,t,q,filename):
    assert not np.isin(groups[t],groups[q]).any()
    path=OUT/filename
    if not path.exists():
        forest=ExtraTreesClassifier(n_estimators=96,max_features=.8,min_samples_leaf=6,
                                    random_state=29877,n_jobs=2)
        linear=LogisticRegression(C=.32,solver='newton-cholesky',max_iter=150)
        a=forest.fit(x[t],y[t]).predict_proba(x[q])[:,1]
        b=linear.fit(phi[t],y[t]).predict_proba(phi[q])[:,1]
        np.savez_compressed(path,t=t,q=q,labels=y[t],ids=ids[q],p=np.column_stack([a,b]))
    with np.load(path) as z:
        for k,v in [('t',t),('q',q),('labels',y[t]),('ids',ids[q])]:
            np.testing.assert_array_equal(z[k],v)
        return z['p']


def collect(frame,ids,y,folds):
    n=len(y)
    x,phi=model_inputs(frame)
    groups=frame.PassengerId.str[:4].to_numpy()
    bag={k:np.full((len(ids),8,3),np.nan) for k in folds}
    with np.load(HISTORY/'aligned.npz') as source:
        for k,v in [('ids',ids),('y',y),*list(folds.items())]:
            np.testing.assert_array_equal(source[k],v)
        for name in folds:
            bag[name][:,:,0]=source[name+'_bag_scores']
    random,ordered=folds['random'],folds['ordered']
    for i in range(8):
        for j in range(8):
            t=np.flatnonzero((random!=i)&(ordered!=j))
            q=np.flatnonzero((random==i)|(ordered==j))
            filename=f'cell_{i}_{j}.npz'
            with np.load(HISTORY/filename) as z:
                for k,v in [('t',t),('q',q),('pid',ids[q]),('labels',y[t])]:
                    np.testing.assert_array_equal(z[k],v)
                p=z['p']
            additional=add_models(x,phi,y,groups,ids,t,q,filename)
            for name,present,inner in [('random',random[q]==i,j),('ordered',ordered[q]==j,i)]:
                np.testing.assert_array_equal(bag[name][q[present],inner,0],p[present])
                bag[name][q[present],inner,1:]=additional[present]
        print('rehydrated crossed deletion row',i,flush=True)
    test=np.arange(n,len(ids))
    for mode,fold in folds.items():
        other='ordered' if mode=='random' else 'random'
        for k in range(8):
            t=np.flatnonzero(fold!=k)
            bag[other][n:,k,1:]=add_models(x,phi,y,groups,ids,t,test,f'{mode}_test_{k}.npz')
    assert all(np.isfinite(p).all() and ((p>=0)&(p<=1)).all() for p in bag.values())
    return bag


def joint_features(p):
    # Each row corresponds to one passenger; column r means exactly the same excluded
    # set of training bookings for all algorithms. This alignment is the tested information.
    dp=p-p.mean(1,keepdims=True)
    out=[]
    for a,b in combinations(range(3),2):
        covariance=(dp[:,:,a]*dp[:,:,b]).mean(1)
        denominator=(dp[:,:,a].var(1)*dp[:,:,b].var(1))**.5
        out.extend([covariance/(denominator+.00020),
                    ((p[:,:,a]>p[:,:,b]).mean(1)-.5)*2,
                    ((p[:,:,a]>0)&(p[:,:,b]>0)).mean(1)])
    out.append(dp.mean(2).std(1))
    return np.column_stack(out)


def features(probs,parent,confidence):
    p=(probs-.5)*np.where(parent,-1.,1.)[:,None,None]
    mean=p.mean(1)
    base=np.c_[parent,confidence,np.minimum(confidence,1.),mean,mean*parent[:,None],mean.std(1)]
    within=np.c_[base,p.std(1),(p>0).mean(1),p.min(1),p.max(1)]
    # Per-person independent permutations preserve every model's entire marginal distribution.
    rng=np.random.default_rng(29315)
    perm=np.argsort(rng.random(p.shape),axis=1)
    sham=np.take_along_axis(p,perm,axis=1)
    np.testing.assert_array_equal(np.sort(sham,axis=1),np.sort(p,axis=1))
    return [base,within,np.c_[within,joint_features(p)],np.c_[within,joint_features(sham)]]


def readouts(designs,fold,known,wrong,groups,mode):
    n=len(wrong)
    assignment=split_test(groups[n:],mode,groups[:n],fold)
    out=np.full((len(groups),len(designs)),np.nan)
    for k in range(8):
        hold=np.flatnonzero(fold==k)
        tst=n+np.flatnonzero(assignment==k)
        order=np.unique(groups[hold])
        if mode=='random':
            order=np.random.default_rng(29835+k).permutation(order)
        blocks=np.array_split(order,4)
        sub=(np.searchsorted([b.max() for b in blocks[:-1]],groups[tst]) if mode=='ordered'
             else np.array([int(v)%4 for v in groups[tst]],dtype=int))
        for j,b in enumerate(blocks):
            omit=np.isin(groups[hold],b)
            t=hold[known[hold]&~omit]
            q=np.r_[hold[omit],tst[sub==j]]
            assert not np.isin(groups[t],groups[q]).any()
            for a,features in enumerate(designs):
                scaler=StandardScaler().fit(features[t])
                model=LogisticRegression(C=.035,solver='newton-cholesky')
                model.fit(scaler.transform(features[t]),wrong[t])
                out[q,a]=model.decision_function(scaler.transform(features[q]))
    assert np.isfinite(out).all()
    return out


def main():
    frame,y,g,ids,folds,confidence,base,masks,solo=data()
    n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    OUT.mkdir(exist_ok=True)
    bag=collect(frame,ids,y,folds)
    report=dict(primary=PRIMARY,models=['LightGBM fare features (archived)','ExtraTrees on passenger/booking features',
                        'ridge logistic regression on manifest and fixed nonlinear random features'],
                reference='82.464% scored coupled-service parent; official submission predictions reproduced by its source reader.',
                protocol='64 fits per architecture: leave one entire shuffled and one entire ordered outer booking block out; for each held passenger compare the eight paired inner deletions. Additional per-model fixed-seed fits use the exact same rows as the archived eight LightGBM refits. Score incumbent error only on disjoint calibration bookings within each outer fold. Test uses eight leave-one-block models per architecture.',
                controls='Means only, within-method sensitivity, and joint synchronized changes. The permutation placebo preserves the complete set of eight predictions of each algorithm for each passenger and destroys synchronization between algorithms. Primary is new flips arising after adding synchronized features.',
                cautions='Archives vary the LightGBM seed with the deletion; measured dispersion includes that contribution. The other two algorithms hold seeds fixed. Most training samples overlap across the eight deletion fits. Random and ordered assessments share the same 64 fits and passenger labels. Bookings are the unit of outer and inner exclusion.',
                results={})
    saved={}
    for mode,fold in folds.items():
        p=bag[mode]
        current=base[mode]
        wrong=current[:n]!=y
        core=masks[mode]['hard']&~votes(mode,ids,y,current)[:n].any(1)
        assert int((core&wrong).sum())=={'random':720,'ordered':705}[mode]
        scope=dict(masks[mode],previously_unreached=core,unreached_solo=core&solo[:n],
                   unreached_party=core&~solo[:n])
        designs=features(p,current,confidence)
        logits=readouts(designs,fold,masks[mode]['all'],wrong,groups,mode)
        means,within,paired,sham=logits.T
        oppose=(p>=.5)!=current[:,None,None]
        stable=oppose.all(1)
        variable=oppose.any(1)&~stable
        flags={'means_error_head':means>0,'within_error_head':within>0,'paired_error_head':paired>0,
               'placebo_error_head':sham>0,PRIMARY:(paired>0)&(within<=0),
               'added_by_shuffled_deletion':(sham>0)&(within<=0),
               'added_by_within_sensitivity':(within>0)&(means<=0),
               'stable_any':stable.any(1),'stable_two':stable.sum(1)>=2,
               'unstable_only':variable.any(1)&~stable.any(1),
               'no_alternative_prediction':~oppose.any((1,2))}
        for j,name in enumerate(('boost','extra_trees','random_features')):
            flags[name+'_stable'] = stable[:,j]
            flags[name+'_variable'] = variable[:,j]
        row={}
        for name,flag in flags.items():
            stats={}
            for label,m in scope.items():
                fix=int((m&flag[:n]&wrong).sum())
                harm=int((m&flag[:n]&~wrong).sum())
                stats[label]=dict(fixed=fix,harmed=harm,net=fix-harm)
            signed=flag[:n]*np.where(wrong,1,-1)
            stats['fold_net']=[int(signed[masks[mode]['all']&(fold==k)].sum()) for k in range(8)]
            stats['test']=int(flag[n:].sum())
            row[name]=stats
        report['results'][mode]={'rules':row,'eligible':{k:[int(m.sum()),int((m&wrong).sum())] for k,m in scope.items()},
              'blind_error_log_loss_by_design':[float((np.logaddexp(0,z[core])-wrong[core]*z[core]).mean()) for z in logits[:n].T]}
        concentration = {}
        for j,name in enumerate(('means','within','paired','shuffled')):
            selection = np.zeros(n, bool)
            for k in range(8):
                for outcome in (False, True):
                    ix = np.flatnonzero(core & (fold==k) & (current[:n]==outcome))
                    amount = int(np.ceil(.1*len(ix)))
                    chosen = np.argsort(-logits[ix,j],kind='stable')[:amount]
                    selection[ix[chosen]] = True
            concentration[name] = dict(top_decile_reviewed=int(selection.sum()),
                errors_in_top_decile=int((selection&wrong).sum()),
                auc=float(roc_auc_score(wrong[core],logits[:n,j][core])))
        report['results'][mode]['ranking_unreached'] = concentration
        saved[mode]=p
        saved[mode+'_readout']=logits
        saved[mode+'_core']=core
        print(mode,row[PRIMARY]['all'],[(k,row[k]['previously_unreached']) for k in
                                         ('stable_any','unstable_only','no_alternative_prediction',PRIMARY)],flush=True)
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,random_fold=folds['random'],ordered_fold=folds['ordered'],**saved)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        main()
