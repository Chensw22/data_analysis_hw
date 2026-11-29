"""Label heterogeneity inside passenger profiles, using separate bookings to select and estimate splits."""
import json

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.model_selection import GroupKFold
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from complementary_error_coverage_n29 import votes
from coupled_service_champion_n29 import ART, ROOT, data
from price_implied_deck_n26 import FEES

OUT = ART/'nov29_honest_profile_subdivisions'
REPORT = ROOT/'reports/nov23_matched_learning_curve/honest_profile_subdivisions.json'
PRIMARY = 'independent_splits_confirm_increment'


def profile_code(*values):
    key = pd.DataFrame({i:a for i,a in enumerate(values)})
    return key.groupby(list(key.columns),sort=False,dropna=False).ngroup().to_numpy()


def fields(frame):
    fees = frame[FEES]
    grp = frame.PassengerId.str[:4]
    size = grp.map(grp.value_counts()).to_numpy()
    solo = size==1
    paid = fees.gt(0).to_numpy()
    total = fees.sum(axis=1).to_numpy()
    reported = fees.notna().sum(axis=1).to_numpy()
    age = frame.Age.fillna(-1).to_numpy()
    ageband = np.digitize(age,[0,13,20,35,55])
    band = np.digitize(total,[.1,500,1200,2500])
    count = paid.sum(1).clip(0,3)
    sleep = frame.CryoSleep
    orig = frame.HomePlanet
    dest = frame.Destination
    cats = pd.get_dummies(frame[['HomePlanet','CryoSleep','Destination','VIP']].astype('string').fillna('?'),dtype=float)
    pos = frame.PassengerId.str[5:].astype(int).to_numpy()
    bill = fees.fillna(0).to_numpy()
    member_values = np.c_[np.maximum(age,0),age>=0,frame.CryoSleep.eq(True),np.log1p(total),paid]
    peer = pd.DataFrame(member_values).groupby(grp).transform('sum').to_numpy()-member_values
    peer = peer/np.maximum(size-1,1)[:,None]
    x = np.c_[cats,age,ageband,np.log1p(bill),fees.isna(),paid,bill/(total[:,None]+1),np.log1p(total),
              count,reported,size,pos,peer]
    assert np.isfinite(x).all()
    # Coarse, overlapping matches consistently include isolated and group passengers.
    coarse = [profile_code(orig,sleep,solo,count),profile_code(sleep,solo,ageband,band)]
    exact = profile_code(orig,sleep,dest,frame.VIP,frame.Age,size,*[fees[c] for c in FEES])
    close = profile_code(orig,sleep,dest,frame.VIP,ageband,solo,
                         *[np.digitize(fees[c].fillna(-1),[0,.1,200,700,1600]) for c in FEES])
    return x,coarse,[exact,close]


def tabulate(code,y,routing,estimation,query,x,shuffle,seed):
    # No query outcome enters any operation. Each queried profile receives a
    # cell prior from estimation orders and a shrunken posterior from its leaf.
    size=int(code.max())+1
    n_cell = np.bincount(code[estimation],minlength=size)
    hits = np.bincount(code[estimation],weights=y[estimation],minlength=size)
    prior=(hits+4*y[estimation].mean())/(n_cell+4)
    ans = np.column_stack([prior[code[query]],prior[code[query]]])
    rng=np.random.default_rng(seed)
    for c in np.unique(code[query]):
        route=routing[code[routing]==c]
        est=estimation[code[estimation]==c]
        qi=np.flatnonzero(code[query]==c)
        if len(route)<32 or len(est)<12 or np.unique(y[route]).size<2:
            continue
        label=y[route]
        if shuffle:
            label=rng.permutation(label)
        tree=DecisionTreeClassifier(criterion='log_loss',max_depth=3,min_samples_leaf=16,
                                    max_features=None,random_state=29610)
        tree.fit(x[route],label)
        leaf=tree.apply(x[est])
        leafq=tree.apply(x[query[qi]])
        mass=np.bincount(leaf,minlength=tree.tree_.node_count)
        success=np.bincount(leaf,weights=y[est],minlength=tree.tree_.node_count)
        ans[qi,1]=(success[leafq]+12*prior[c])/(mass[leafq]+12)
    return logit(ans.clip(.003,.997))


def diagnostic(code,y,train,q):
    width=int(code.max())+1
    count=np.bincount(code[train],minlength=width)
    pos=np.bincount(code[train],weights=y[train],minlength=width)
    return np.column_stack([count[code[q]],pos[code[q]]]).astype(int)


def calculate(x,coarse,exact,y,groups,t,q):
    halves=list(GroupKFold(2,shuffle=True,random_state=29490).split(t,groups=groups[t]))
    scores=np.empty((len(q),len(coarse),2,3))
    assert not np.isin(groups[t],groups[q]).any()
    for j,code in enumerate(coarse):
        for k,(a,b) in enumerate(halves):
            route,est=t[a],t[b]
            assert not np.isin(groups[route],groups[est]).any()
            s=tabulate(code,y,route,est,q,x,False,29487+j)
            sham=tabulate(code,y,route,est,q,x,True,29487+j)
            np.testing.assert_array_equal(s[:,0],sham[:,0])
            scores[:,j,k]=np.column_stack([s,sham[:,1]])
    counts=np.stack([diagnostic(code,y,t,q) for code in exact],axis=1)
    return scores,counts


def decisions(scores,ref,conf):
    parent,alt,sham=scores.mean(axis=(1,2)).T
    direction=np.where(ref,-1.,1.)
    opp=(alt>=0)!=ref
    both=((scores[:,:,:,1].mean(1)>=0)!=ref[:,None]).all(1)
    delta=(alt-parent)*direction
    return dict(coarse=(parent>=0)!=ref,local_subdivision=opp,
                placebo_subdivision=(sham>=0)!=ref,
                new_over_coarse=opp&((parent>=0)==ref),corroborated=both,
                increment=opp&(delta>conf),
                independent_splits_confirm_increment=both&(delta>conf),
                corroborated_real_only=both&((sham>=0)==ref))


def main():
    frame,y,g,ids,folds,confidence,base,masks,solo=data()
    n=len(y)
    groups=frame.PassengerId.str[:4].to_numpy()
    x,coarse,exact=fields(frame)
    OUT.mkdir(exist_ok=True)
    report={'parent':'proposal_n29_coupled_service_families, 82.464% official',
            'primary':PRIMARY,'design':'No cabin, geographic coordinates, passenger names or order sequence. Two coarse matches group observations by (origin/sleep/solo/number of positive services) or (sleep/solo/age band/bill band). For each match, one half of training bookings chooses depth-three feature splits; the untouched half estimates outcome rates with 12 prior observations at the cell prevalence. Reverse both halves. Compare to the same unsplit cells and to trees selected using outcome permutations within cells.',
            'limits':'Exact profiles exclude cabin and passenger identifiers; conflicting labels do not establish an irreducible error rate or mislabeled examples. Continuous register values and amounts are discretized only for the stricter near-match audit. Random and ordered protocols hold out entire bookings and share passenger outcomes. Test rows are unlabeled.',
            'results':{}}
    cache={}
    for mode,fold in folds.items():
        ref=base[mode]
        wrong=ref[:n]!=y
        blind=masks[mode]['hard']&~votes(mode,ids,y,ref)[:n].any(1)
        assert int((blind&wrong).sum())=={'random':720,'ordered':705}[mode]
        paid = frame.iloc[:n][FEES].gt(0).any(axis=1).to_numpy()
        scope={**masks[mode],'three_unopposed':blind,'three_unopposed_paid':blind&paid,
               'three_unopposed_no_positive':blind&~paid,'three_unopposed_solo':blind&solo[:n],
               'three_unopposed_party':blind&~solo[:n]}
        scores=np.zeros((len(ids),2,2,3))
        counts=np.zeros((len(ids),2,2),int)
        for k in range(9):
            t=np.flatnonzero(fold!=k)
            q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=OUT/(f'{mode}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                z,stats=calculate(x,coarse,exact,y,groups,t,q)
                np.savez_compressed(path,train=t,held=q,training_labels=y[t],passenger=ids[q],scores=z,counts=stats)
            with np.load(path) as z:
                for key,a in [('passenger',ids[q]),('held',q),('train',t),('training_labels',y[t])]:
                    np.testing.assert_array_equal(z[key],a)
                scores[q],counts[q]=z['scores'],z['counts']
        row={'matching':{},'policies':{},'scopes':{}}
        for name,m in scope.items():
            row['scopes'][name]=dict(n=int(m.sum()),errors=int((m&wrong).sum()))
        flags=decisions(scores,ref,confidence)
        for j,label in enumerate(['exact_nonspatial_profile','binned_nonspatial_profile']):
            hits,pos=counts[:,j].T
            conflict=(pos>0)&(pos<hits)
            # Require two distinct training rows. Strict majorities avoid breaks on ties.
            dissent=np.where(ref,(hits-pos)>pos,pos>(hits-pos))&(hits>=2)
            row['matching'][label]={}
            for name,m in scope.items():
                row['matching'][label][name]=dict(any_other_match=int((m&(hits[:n]>0)).sum()),
                    any_matching_wrong=int((m&wrong&(hits[:n]>0)).sum()),
                    mixed_labels=int((m&conflict[:n]).sum()),mixed_labels_wrong=int((m&wrong&conflict[:n]).sum()),
                    majority_dissent_fixed=int((m&wrong&dissent[:n]).sum()),majority_dissent_harmed=int((m&~wrong&dissent[:n]).sum()),
                    unmatched_wrong=int((m&wrong&(hits[:n]==0)).sum()),
                    all_matched_labels_support_parent_wrong=int((m&wrong&(hits[:n]>0)&
                            (np.where(ref[:n],pos[:n],hits[:n]-pos[:n])==hits[:n])).sum()),
                    all_matched_labels_oppose_parent_wrong=int((m&wrong&(hits[:n]>0)&
                            (np.where(ref[:n],pos[:n],hits[:n]-pos[:n])==0)).sum()))
                d=row['matching'][label][name]
                assert sum(d[key] for key in ['unmatched_wrong','mixed_labels_wrong',
                       'all_matched_labels_support_parent_wrong','all_matched_labels_oppose_parent_wrong'])==int((m&wrong).sum())
            flags[label+'_majority']=dissent
        for name,flag in flags.items():
            r={}
            for s,m in scope.items():
                fix=int((flag[:n]&m&wrong).sum())
                harm=int((flag[:n]&m&~wrong).sum())
                r[s]=dict(fixed=fix,harmed=harm,net=fix-harm)
            signed=flag[:n]*np.where(wrong,1,-1)
            r['fold_net']=[int(signed[masks[mode]['all']&(fold==k)].sum()) for k in range(8)]
            r['test_changes']=int(flag[n:].sum())
            row['policies'][name]=r
        cache[mode]=scores
        cache[mode+'_matching']=counts
        cache[mode+'_blind']=blind
        report['results'][mode]=row
        print(mode,row['policies'][PRIMARY],row['matching']['exact_nonspatial_profile']['three_unopposed'],flush=True)
    np.testing.assert_array_equal(cache['random'][n:],cache['ordered'][n:])
    np.savez_compressed(OUT/'aligned.npz',ids=ids,y=y,random_parent=base['random'],ordered_parent=base['ordered'],
                        random_fold=folds['random'],ordered_fold=folds['ordered'],confidence=confidence,**cache)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        main()
