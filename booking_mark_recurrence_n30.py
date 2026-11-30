"""Measure recurrence of registration marks on the clock of eligible whole bookings."""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels
from paired_view_interactions_n28 import matrices
from three_tied_releases_n30 import data

OUT = ART / 'nov30_booking_mark_recurrence'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/booking_mark_recurrence_n30.json'


def recurrence(frame, seed=None):
    order, member = np.unique(frame.PassengerId.str[:4], return_inverse=True)
    clock = np.arange(len(order))
    if seed is not None:
        rng = np.random.default_rng(seed)
        # Move complete bookings together locally. The surrounding distribution of
        # passengers, within-booking correlations and slow trends stay intact.
        for block in np.array_split(clock.copy(), int(np.ceil(len(clock)/128))):
            clock[block] = rng.permutation(block)
    cabin = frame.Cabin.str.split('/', expand=True)
    recorded = lambda values: values.astype('string').fillna('?').to_numpy(str)
    deck = recorded(cabin[0])
    side = recorded(cabin[2])
    origin = recorded(frame.HomePlanet)
    dest = recorded(frame.Destination)
    sleep = recorded(frame.CryoSleep)
    costs = frame[FEES].fillna(0).to_numpy()
    basket = np.where(costs.max(1)>0, costs.argmax(1).astype(str), 'zero')
    booking_clock = clock[member]
    design = []
    channels = [('planet_side', origin, side), ('planet_deck', origin, deck),
                ('deck_side', deck, side), ('deck_destination', deck, dest),
                ('planet_destination', origin, dest), ('deck_sleep', deck, sleep),
                ('deck_service', deck, basket), ('planet_service', origin, basket)]
    for _, exposure, mark in channels:
        features = np.zeros((len(frame), 4))
        for key in np.unique(exposure):
            if key == '?':
                continue
            include = exposure == key
            times = np.unique(booking_clock[include])
            for value in np.unique(mark[include]):
                if value == '?':
                    continue
                rows = np.flatnonzero(include & (mark == value))
                event, inv = np.unique(np.searchsorted(times, booking_clock[rows]), return_inverse=True)
                if len(event) < 3:
                    continue
                # An order can contain more than one passenger with this mark.
                # Neighbours are always different orders. Distance counts the
                # opportunity to recur, excluding all unrelated bookings.
                left = np.r_[np.nan, np.diff(event)]
                right = np.r_[np.diff(event), np.nan]
                lo = (event-100).clip(0)
                hi = (event+101).clip(max=len(times))
                local = np.searchsorted(event, hi)-np.searchsorted(event, lo)
                rate = (local-1+4*(len(event)/len(times)))/(hi-lo-1+4)
                before = np.nan_to_num(np.log(rate*left), nan=0.).clip(-4, 4)
                after = np.nan_to_num(np.log(rate*right), nan=0.).clip(-4, 4)
                features[rows] = np.stack([before, after, np.minimum(before, after),
                                           np.maximum(before, after)], axis=1)[inv]
        design.append(features)
    return np.column_stack(design)


def terms(context, frame):
    costs = frame[FEES].gt(0).to_numpy()
    sleep = frame.CryoSleep.eq(True).to_numpy(bool)
    child = frame.Age.lt(13).to_numpy(bool)
    size = frame.groupby(frame.PassengerId.str[:4]).PassengerId.transform('size').to_numpy()
    return np.column_stack([context] + [context * flag[:, None] for flag in
                            (costs.any(1), sleep, child, size>1)])


def offset(x, odds, train, y, query):
    v = x[train]
    def loss(weight):
        raw = odds + v @ weight
        return (np.logaddexp(0, raw)-y[train]*raw).sum()+32*(weight@weight), v.T@(expit(raw)-y[train])+64*weight
    opt = minimize(loss, np.zeros(x.shape[1]), jac=True, method='L-BFGS-B', options={'maxiter':220})
    if not opt.success:
        raise RuntimeError(opt.message)
    return x[query] @ opt.x


def fit(x, features, y, group, train, query):
    assert not np.isin(group[train],group[query]).any()
    scores = []
    for growth, calibration in GroupKFold(2,shuffle=True,random_state=37199).split(train,groups=group[train]):
        grow, cal = train[growth], train[calibration]
        model = tree().fit(x[grow],y[grow])
        reference = model.predict(x[cal],raw_score=True)
        base = model.predict(x[query],raw_score=True)
        scores.append(np.column_stack([base,*[base+offset(z, reference, cal, y, query) for z in features]]))
    return np.stack(scores,axis=1)


def run():
    frame,y,_,ids,folds,confidence,base,masks,solo,same = data()
    n = len(y)
    group = frame.PassengerId.str[:4].to_numpy()
    x = np.column_stack(matrices(frame))
    features = [terms(recurrence(frame,seed),frame) for seed in (None,38101,38102)]
    assert all(np.isfinite(z).all() and z.shape==(len(frame),160) for z in features)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'],ids)
        blind = z['blind']
    _, opinions = opinion_panels(frame,y,ids,folds,base,blind,frame[FEES].gt(0).any(axis=1).to_numpy())
    silent = blind[:n] & ~opinions[0][:n].any(1) & ~opinions[1][:n].any(1)
    assert (silent & (base['random'][:n]!=y)).sum()==554
    OUT.mkdir(exist_ok=True)
    results, all_flags = {}, {}
    for tag,fold in folds.items():
        raw = np.empty((len(frame),2,4))
        for k in range(9):
            train = np.flatnonzero(fold!=k)
            query = np.flatnonzero(fold==k) if k<8 else np.arange(n,len(frame))
            path = OUT/(f'{tag}_{k}.npz' if k<8 else 'test.npz')
            if not path.exists():
                prediction = fit(x,features,y,group,train,query)
                np.savez_compressed(path, ids=ids[query], t=train, labels=y[train], scores=prediction)
            with np.load(path) as z:
                for key,v in [('ids',ids[query]),('t',train),('labels',y[train])]:
                    np.testing.assert_array_equal(z[key],v)
                raw[query] = z['scores']
        side = np.where(base[tag],-1.,1.)
        signed = raw * side[:,None,None]
        original, real, sham1, sham2 = signed.mean(1).T
        lift = real-original
        plans = dict(direct=real>0, crossing=(real>0)&(original<=0),
                     exceeds_controls=(real>0)&(original<=0)&(sham1<=0)&(sham2<=0),
                     over_parent=(real>0)&(lift>confidence),
                     both_halves=(signed[:,:,1]>0).all(1)&(lift>confidence)&(real>np.maximum(sham1,sham2)))
        wrong = base[tag][:n]!=y
        results[tag] = {'avg_log_loss': np.mean(np.logaddexp(0,raw[:n].mean(1))-y[:,None]*raw[:n].mean(1),axis=0).tolist(),
                        'rules':{}}
        all_flags[tag] = {}
        for key, flag in plans.items():
            edit = flag & same[tag]
            all_flags[tag][key] = edit
            scopes = dict(all=masks[tag]['all'],new_orders=masks[tag]['new_orders'],six_unreached=blind[:n],silent=silent)
            results[tag]['rules'][key] = {label:count(edit[:n],scope,wrong) for label,scope in scopes.items()}
            results[tag]['rules'][key]['test_full_fit'] = int(edit[n:].sum())
        print(tag,results[tag],flush=True)
    common = {}
    for key in plans:
        flag = all_flags['random'][key][:n] & all_flags['ordered'][key][:n]
        common[key] = {label:count(flag,scope,base['random'][:n]!=y) for label,scope in
                       dict(silent=silent,six_unreached=blind[:n]).items()}
    results['same_passengers_both'] = common
    results['method'] = ('Measure the distance to the previous and next distinct order sharing a registration mark '
                         'on an opportunity clock restricted to the corresponding home planet or deck. Divide by '
                         'local expected spacing. Compare the genuine sequence against two within-128-order shuffles. '
                         'Fit residual log odds on separate bookings from the base classifier. All 8,693 labels '
                         'are held out in turn under each split; 8,532 parent-replayable labels enter all counts. '
                         'Test uses one full-training fit. No outcome is used for building recurrence features.')
    REPORT.write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
