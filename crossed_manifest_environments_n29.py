"""Replicate interactions by exchanging two real passenger profiles across disjoint booking environments."""
import json

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, data, tree
from mixed_field_occlusion_n29 import design
from repeated_archive_misses_n26 import count
from tilted_learning_paths_n29 import split_test

CACHE = ART / 'nov29_crossed_manifest_environments'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/crossed_manifest_environments.json'
DONORS = 12
PRIMARY = 'cross_environment_confirmed'


def donor_rows(frame, train, query, seed):
    # Keep swaps inside the same broad origin/cryosleep/payment class.
    # Back off only for genuinely absent joint classes in the training population.
    level = (frame.HomePlanet.fillna('?').astype(str) + '/' + frame.CryoSleep.astype('string').fillna('?') +
             '/' + frame[FEES].gt(0).any(axis=1).astype(str)).to_numpy()
    paid = frame[FEES].gt(0).any(axis=1).to_numpy()
    rng = np.random.default_rng(seed)
    donors = np.empty((len(query), DONORS), int)
    for cell in np.unique(level[query]):
        belongs = np.flatnonzero(level[query] == cell)
        support = train[level[train] == cell]
        if not len(support):
            support = train[paid[train] == paid[query[belongs[0]]]]
        donors[belongs] = rng.choice(support, size=(len(belongs), DONORS))
    return donors


def crossed_score(model, x, query, donors, context):
    # If F(context, lifestyle) is additive, this contrast vanishes exactly.
    # Identical reference donors are used by the pooled and all six standalone fits.
    d = donors.reshape(-1)
    q = np.repeat(query, DONORS)
    left = x[q].copy()
    left[:, ~context] = x[d][:, ~context]
    right = x[q].copy()
    right[:, context] = x[d][:, context]
    all_rows = np.vstack([x[query], x[d], left, right])
    raw = model.booster_.predict(all_rows, raw_score=True, num_threads=2)
    actual = raw[:len(query)]
    other, mixed_a, mixed_b = np.split(raw[len(query):], 3)
    interaction = actual + (other - mixed_a - mixed_b).reshape(len(query), DONORS).mean(axis=1)
    return np.column_stack([actual, interaction])


def fit(frame, x, y, groups, train, query):
    unique = np.unique(groups[train])
    era = np.array_split(unique, 3)
    control = np.array_split(np.random.default_rng(29866).permutation(unique), 3)
    partitions = [train]
    for split in (era, control):
        pieces = [train[np.isin(groups[train], rows)] for rows in split]
        np.testing.assert_array_equal(np.sort(np.concatenate(pieces)), train)
        partitions.extend(pieces)
    donors = donor_rows(frame, train, query, 29915)
    # Registration, origin/destination, berth and booking context remain intact.
    # Lifestyle is age, sleep, VIP and the original five charges.
    context = np.isin(np.arange(x.shape[1]), [0,1,5,6,7,13,14])
    out = []
    for rows in partitions:
        assert not np.isin(groups[rows], groups[query]).any()
        model = tree().set_params(n_estimators=125,min_child_samples=25,num_leaves=15,random_state=29658)
        model.fit(x[rows], y[rows])
        out.append(crossed_score(model, x, query, donors, context))
    return np.stack(out, axis=1), np.array([len(part) for part in partitions])


def decisions(scores, parent, margin):
    toward_opposite = np.where(parent, -1., 1.)
    direct = scores[:,:,0] * toward_opposite[:,None]
    interactions = scores[:,:,1] * toward_opposite[:,None]
    flags = {'pooled_direct': direct[:,0]>0,
             'pooled_interaction': (direct[:,0]>0)&(interactions[:,0]>margin)}
    for name, region in [('cross_environment', slice(1,4)), ('random_partition',slice(4,7))]:
        consensus = (direct[:,region]>0).all(1)
        shifts = interactions[:,region]
        flags[name+'_direct'] = consensus
        flags[name+'_confirmed'] = ((direct[:,0]>0) & consensus & (interactions[:,0]>margin) &
                                     (shifts>0).all(1) & (np.median(shifts,axis=1)>margin))
        flags[name+'_interaction_without_pooled_gate'] = consensus & (shifts>0).all(1) & (np.median(shifts,axis=1)>margin)
    return flags


def held_readout(scores, parent, confidence, fold, groups, known, y, mode):
    """Learn an error probability after fixing every first-stage model and held booking."""
    n = len(y)
    s = np.where(parent, -1., 1.)[:, None]
    direct = scores[:, :, 0]*s
    effects = scores[:, :, 1]*s
    global_view = np.c_[confidence, parent, direct[:,0], effects[:,0]]
    def append_distribution(x, vals):
        return np.c_[x, np.sort(vals, axis=1)]
    eras = append_distribution(global_view, direct[:,1:4])
    designs = [global_view, eras, append_distribution(eras, effects[:,1:4]),
               append_distribution(append_distribution(global_view, direct[:,4:]), effects[:,4:])]
    out = np.full((len(scores),len(designs)), np.nan)
    test_fold = split_test(groups[n:], mode, groups[:n], fold)
    wrong = parent[:n] != y
    for k in range(8):
        held = np.flatnonzero(fold==k)
        tst = n + np.flatnonzero(test_fold==k)
        orders = np.unique(groups[held])
        if mode == 'random':
            orders = np.random.default_rng(29457+k).permutation(orders)
        blocks = np.array_split(orders, 4)
        assigned = (np.searchsorted([b.max() for b in blocks[:-1]], groups[tst]) if mode=='ordered'
                    else np.array([int(g)%4 for g in groups[tst]], dtype=int))
        for j, block in enumerate(blocks):
            leave = np.isin(groups[held],block)
            train = held[~leave & known[held]]
            query = np.r_[held[leave],tst[assigned==j]]
            assert not np.isin(groups[train],groups[query]).any()
            for i,x in enumerate(designs):
                scaler = StandardScaler().fit(x[train])
                model = LogisticRegression(C=.08,solver='newton-cholesky')
                model.fit(scaler.transform(x[train]), wrong[train])
                out[query,i] = model.decision_function(scaler.transform(x[query]))
    assert np.isfinite(out).all()
    return out


def run():
    frame, y, g, ids, folds, confidence, base, masks, _ = data()
    groups = frame.PassengerId.str[:4].to_numpy()
    x, _, _ = design(frame)
    assert x.shape[1] == 15
    n = len(y)
    CACHE.mkdir(exist_ok=True)
    report = dict(primary=PRIMARY,folds={},parent='proposal_n29_zero_receipt_density',
           design='Within the same origin, sleep and positive-charge class, exchange all lodging/booking attributes against the whole age/sleep/charge profile of 12 real training donors. Double difference of predicted log odds removes both additive components. Compare pooled fit to three independently trained models from contiguous thirds of training booking IDs and three disjoint random booking fits of similar size.',
           correction='Selected before fitting: flip only where pooled and all three separate era classifiers oppose incumbent and pooled plus median era interaction individually exceeds incumbent proxy log-odds margin, with all three interaction signs opposite incumbent.',
           limitations='Booking IDs order the three environments; actual embarkation timestamps are unavailable. Both schemes reuse passenger labels and the historically selected incumbent. The margin is the absolute median foundation log odds before historical edits. Test features and labels are not used to fit gradients; test roster attributes enter only the label-free booking size counts. Interaction swaps estimate a model response, not a causal effect.')
    report['secondary_readout'] = 'Within each outer holdout, four more whole-booking blocks separately train/evaluate an error classifier from either pooled scores, pooled plus all three era logits, or additionally the era interaction distribution. Same-size random-partition scores form a control. Each official query is mapped to one held-out readout and uses the independently full-fit raw scores.'
    arrays = {}
    for mode, fold in folds.items():
        scores = np.full((len(ids),7,2), np.nan)
        for k in range(9):
            test = k == 8
            q = np.arange(n,len(ids)) if test else np.flatnonzero(fold==k)
            t = np.arange(n) if test else np.flatnonzero(fold!=k)
            path = CACHE / ('full_fit.npz' if test else f'{mode}_{k}.npz')
            if not path.exists():
                s, counts = fit(frame, x, y, groups, t, q)
                np.savez_compressed(path,ids=ids[q],t=t,q=q,labels=y[t],scores=s,training_sizes=counts)
            with np.load(path) as z:
                for key, a in [('ids',ids[q]),('t',t),('q',q),('labels',y[t])]:
                    np.testing.assert_array_equal(z[key],a)
                scores[q] = z['scores']
            print(mode,k,len(q),flush=True)
        assert np.isfinite(scores).all()
        arrays[mode] = scores
        current = base[mode]
        wrong = current[:n]!=y
        scope = masks[mode].copy()
        with np.load(ART/'nov29_frozen_representation_reach/aligned.npz') as bank:
            np.testing.assert_array_equal(bank['ids'],ids[:n])
            np.testing.assert_array_equal(bank[mode+'_incumbent'],current[:n])
            scope['four_new_models_and_seven_agree'] = bank[mode+'_eligible']
        results = {}
        rules = decisions(scores,current,confidence)
        meta = held_readout(scores, current, confidence, fold, groups, scope['all'], y, mode)
        arrays[mode+'_readout'] = meta
        pooled, eras, enriched, random_control = meta.T
        rules.update(readout_pooled=pooled>0, readout_era_logits=eras>0, readout_era_interactions=enriched>0,
                     readout_induced_by_interaction=(enriched>0)&(eras<=0),
                     readout_induced_over_pooled=(enriched>0)&(pooled<=0),
                     readout_random_interactions=random_control>0)
        for name, flag in rules.items():
            r = {}
            for label, mask in scope.items():
                item = count(flag[:n],mask,wrong)
                item['net'] = item['fixed']-item['harmed']
                r[label] = item
            signed = flag[:n]*np.where(wrong,1,-1)
            r['fold_net'] = [int(signed[scope['all']&(fold==k)].sum()) for k in range(8)]
            r['test_changes'] = int(flag[n:].sum())
            r['local_accuracy'] = float(((current[:n]^flag[:n])[scope['all']]==y[scope['all']]).mean())
            results[name] = r
        report['folds'][mode] = dict(rules=results,
             population={k:{'rows':int(m.sum()),'incumbent_errors':int((m&wrong).sum())} for k,m in scope.items()},
             accuracy_pooled=float(((scores[:n,0,0]>=0)==y).mean()),
             native_accuracy_by_era=[float(((scores[:n,i,0]>=0)==y).mean()) for i in (1,2,3)])
        print(mode,results[PRIMARY],flush=True)
    np.testing.assert_array_equal(arrays['random'][n:],arrays['ordered'][n:])
    np.savez_compressed(CACHE/'aligned.npz',ids=ids,y=y,random=arrays['random'],ordered=arrays['ordered'],
                        random_fold=folds['random'],ordered_fold=folds['ordered'],confidence=confidence,
                        random_parent=base['random'],ordered_parent=base['ordered'],
                        random_readout=arrays['random_readout'],ordered_readout=arrays['ordered_readout'])
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(2):
        run()
