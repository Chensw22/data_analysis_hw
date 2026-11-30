"""Calibrate the stability of a passenger's predicted outcome to field substitutions from comparable bookings."""
import json

import numpy as np
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, tree
from joint_booking_interactions_n30 import OUT as BOOKING
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT = ART / 'nov30_matched_field_decision_fragility'


def measure(views, groups, y, train, query):
    assert not np.isin(groups[train], groups[query]).any()
    x = np.column_stack(views)
    model = tree().fit(x[train], y[train])
    original = model.predict(x[query], raw_score=True)
    normalized = []
    for view in views:
        sigma = view[train].std(0).clip(.125)
        normalized.append(((view-view[train].mean(0))/sigma).clip(-5,5)/np.sqrt(view.shape[1]))
    offsets = np.cumsum([0, *[v.shape[1] for v in views]])
    profile, placebo = [], []
    rng = np.random.default_rng(31109)
    for j,view in enumerate(views):
        context = np.column_stack(normalized[:j]+normalized[j+1:])
        nn = NearestNeighbors(n_neighbors=40,algorithm='ball_tree').fit(context[train])
        ranked = train[nn.kneighbors(context[query], return_distance=False)]
        # Select eight distinct donor orders. The placebo uses the identical donor
        # sets assigned to other queries, severing matching without changing margins.
        donor = np.empty((len(query),8),int)
        for k,bank in enumerate(ranked):
            _,first = np.unique(groups[bank],return_index=True)
            distinct = bank[np.sort(first)]
            if len(distinct)<8:raise RuntimeError('Too few distinct donor bookings')
            donor[k] = distinct[np.linspace(0,min(23,len(distinct)-1),8,dtype=int)]
        for banks, output in [(donor,profile),(donor[rng.permutation(len(query))],placebo)]:
            substituted=np.repeat(x[query],8,axis=0)
            substituted[:,offsets[j]:offsets[j+1]]=view[banks.ravel()]
            logits=model.predict(substituted,raw_score=True).reshape(len(query),8)
            delta=logits-original[:,None]
            output.append(np.c_[delta.mean(1),delta.min(1),delta.max(1),(logits>=0).mean(1)])
    return original,np.column_stack(profile),np.column_stack(placebo)


def fit(views,groups,y,t,q):
    # Train the substitute model and fit its readout on disjoint orders.
    # Query the calibration and held pools separately to keep the placebo pools apart.
    rotation=[]
    for a,b in GroupKFold(2,shuffle=True,random_state=31247).split(t,groups=groups[t]):
        train,cal=t[a],t[b]
        assert not np.isin(groups[cal],groups[q]).any()
        # Fit the same deterministic tree, donor search and training transforms on both calls.
        records=[measure(views,groups,y,train,part) for part in (cal,q)]
        orig,real,fake=[np.concatenate([r[j] for r in records]) for j in range(3)]
        baseline=np.c_[orig,np.maximum(orig,0),np.maximum(-orig-2,0)]
        scores=[]
        for ix in [baseline, np.c_[baseline,real], np.c_[baseline,fake]]:
            center=ix[:len(cal)].mean(0);scale=ix[:len(cal)].std(0).clip(.25)
            design=((ix-center)/scale).clip(-7,7)
            readout=LogisticRegression(C=.15,max_iter=400).fit(design[:len(cal)],y[cal])
            scores.append(readout.decision_function(design[len(cal):]))
        rotation.append(np.column_stack(scores))
    return np.stack(rotation,axis=1)


def decisions(raw,parent,conf):
    signed=raw*np.where(parent,-1.,1.)[:,None,None]
    old,real,fake=signed.mean(1).T
    stable=(signed[:,:,1]>0).all(1)
    return dict(calibrated=real>0,changes_original=(real>0)&(old<=0),matched_only=(real>0)&(fake<=0)&(old<=0),
                stable_crossing=stable&(old<=0),added_over_both=stable&(real-old>conf)&(real-fake>conf))


def run():
    f,y,g,ids,folds,conf,base,masks,_,same=data()
    n=len(y)
    views=matrices(f)
    groups=f.PassengerId.str[:4].to_numpy()
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids);blind=z['blind']
    OUT.mkdir(exist_ok=True)
    rows={}
    for tag,fold in folds.items():
        raw=np.zeros((len(ids),2,3))
        for k in range(9):
            t=np.flatnonzero(fold!=k);q=np.flatnonzero(fold==k) if k<8 else np.arange(n,len(ids))
            path=OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                np.savez_compressed(path,t=t,ids=ids[q],labels=y[t],scores=fit(views,groups,y,t,q))
            with np.load(path) as z:
                for key,v in [('t',t),('ids',ids[q]),('labels',y[t])]:np.testing.assert_array_equal(z[key],v)
                raw[q]=z['scores']
        p=base[tag];rec={}
        for key,use in decisions(raw,p,conf).items():
            flag=use&same[tag]
            row={k:count(flag[:n],mask,p[:n]!=y) for k,mask in dict(all=masks[tag]['all'],six_unreached=blind[:n],
                 fresh=masks[tag]['new_orders']).items()}
            row.update(test=int(flag[n:].sum()),test_six_unreached=int((flag[n:]&blind[n:]).sum()))
            rec[key]=row
        metrics={}
        for key,mask in [('all',masks[tag]['all']),('six_unreached',blind[:n])]:
            probs=expit(raw[:n][mask].mean(1));metrics[key]=np.mean((probs-y[mask,None])**2,axis=0).tolist()
        rows[tag]=dict(paired=rec,brier_original_matched_shuffled=metrics)
        print(tag,[(k,v['all'],v['six_unreached'],v['test']) for k,v in rec.items()],metrics,flush=True)
    rows['method']='Replace one of four manifest views with observed values from eight distinct training bookings selected by proximity in the other three views. Train an outcome readout on original margin plus the range, average shift and vote fraction under each substitution. Controls use margin alone or the same donors reassigned randomly to other passengers. Rotate disjoint fit and calibration orders within each outer split. These substitutions are predictive diagnostics, not simulated true outcomes.'
    (ROOT/'reports/nov23_matched_learning_curve/matched_field_decision_fragility_n30.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):run()
