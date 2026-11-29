"""Audit directional evidence from paired frozen models inside the four-receipt blind spot."""
import json

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from honest_sequential_receipt_density_n28 import OUT, FEES, inputs, tied_six
from repeated_archive_misses_n26 import ART, ROOT, cohort
from verify_zero_receipt_density_n29 import NAME, apply, source

REPORT = ROOT / 'reports/nov23_matched_learning_curve/frozen_representation_reach_n29.json'
CACHE = ART / 'nov29_frozen_representation_reach'
FAMILIES = ('TabICL', 'Nori', 'Mitra')


def odds(p):
    return logit(np.clip(p, .003, .997))


def evidence(frame, ids, y, groups, fold):
    """Every source must identify the exact training support, query and held labels."""
    n = len(y)
    records = {}
    with np.load(ART / 'nov23_full_roster_booking_validation/tabicl.npz') as raw:
        for key, value in [('passenger', ids[:n]), ('fold', fold), ('y', y)]:
            np.testing.assert_array_equal(raw[key], value)
        ordinary = raw['p']
    for i in range(8):
        q = np.flatnonzero(fold == i)
        t = np.flatnonzero(fold != i)
        assert not np.isin(groups[t], groups[q]).any()

        def read(folder, file, key='p', support_key='t', label_key='labels', query_key='q', id_key='passenger'):
            with np.load(ART / folder / file) as z:
                support = z[support_key]
                if support_key in ('t', 'train'):
                    np.testing.assert_array_equal(support, t)
                else:
                    assert np.isin(support, t).all() and len(np.unique(support)) == len(support)
                np.testing.assert_array_equal(z[query_key], q)
                np.testing.assert_array_equal(z[id_key], ids[q])
                np.testing.assert_array_equal(z[label_key], y[support])
                value = z[key]
            assert value.shape == q.shape and np.isfinite(value).all()
            return value

        def pair(name, base, other):
            destination = records.setdefault(name, np.full((n, 2), np.nan))
            destination[q] = np.column_stack([base, other])

        ranks = read('nov28_conditional_spending_tabicl', f'fold_{i}.npz', support_key='train',
                     label_key='truth', query_key='query', id_key='ids')
        pair('TabICL/conditional_spending_percentiles', ordinary[q], ranks)
        for attr in ['cabin_side', 'home_planet', 'dominant_service']:
            kwargs = dict(folder='nov26_inverse_tabicl_manifest', file=f'{i}_{attr}.npz', label_key='train_y')
            masked = read(**kwargs, key='prior')
            restored = read(**kwargs, key='restored')
            if attr == 'dominant_service':
                amounts = np.sort(frame.iloc[q][FEES].fillna(-1).to_numpy(), axis=1)
                identified = (amounts[:, -1] > 0) & (amounts[:, -1] > amounts[:, -2])
                restored = np.where(identified, restored, masked)
            pair(f'TabICL/restore_{attr}', masked, restored)

        own = read('nov26_nori_fare_party', f'own{i}.npz')
        pair('Nori/companion_fare', own, read('nov26_nori_fare_party', f'peer{i}.npz'))
        pair('Nori/nominal_categories', own, read('nov26_nori_nominal_geometry', f'indicator_{i}.npz'))
        raw_nori = read('nov26_nori/context_0', f'fold{i}.npz', id_key='ids')
        pair('Nori/adjacent_cabins', raw_nori, read('nov26_nori_adjacent_manifest', f'real{i}.npz'))

        kwargs = dict(folder='nov27_mitra_fare', support_key='s', id_key='ids')
        raw_mitra = read(**kwargs, file=f'raw{i}.npz')
        fine_mitra = read(**kwargs, file=f'fare{i}.npz')
        with np.load(ART / kwargs['folder'] / f'raw{i}.npz') as z, np.load(ART / kwargs['folder'] / f'fare{i}.npz') as v:
            np.testing.assert_array_equal(z['s'],v['s'])
            np.testing.assert_array_equal(z['sha'],v['sha'])
        pair('Mitra/fare_deck_evidence', raw_mitra, fine_mitra)
    assert all(np.isfinite(v).all() for v in records.values())
    return records


def make_scopes(frame, ids, y, fold, seven, versions, known):
    panels = tied_six(versions, seven, ids, y, fold)
    b = panels['random'][:, 0]
    margin = np.where(b, 1., -1.) * abs(odds(np.median(seven[:, 1:4], axis=1)))
    zero = ~frame[FEES].gt(0).any(axis=1).to_numpy()
    _, official, _ = source(NAME, frame.iloc[len(y):])
    for mode in ('random', 'ordered'):
        views = []
        for path in (OUT, ART/'nov28_paired_view_interactions', ART/'nov29_marginal_service_patterns',
                     ART/'nov29_zero_inflated_services'):
            with np.load(path/'aligned.npz') as z:
                for key, value in [('ids', ids), ('y', y), ('fold', fold)]:
                    np.testing.assert_array_equal(z[key], value)
                views.append(z[mode+'_scores' if path == OUT else mode])
        density, interaction, pattern, inflated = views
        same = (panels[mode] == b[:, None]).all(1)
        base = panels[mode][:, -1] ^ apply(density, margin, b, zero, same)
        np.testing.assert_array_equal(base[len(y):], official)
        sign = np.where(base, -1., 1.)
        scores = np.column_stack([density[:, 3:].mean(1), interaction[:, 1].mean(1),
                                  pattern[:, 1:3].mean(1), inflated[:, 1]])
        unanimous = same & (base == b) & ((seven >= .5) == base[:, None]).all(1)
        blind = unanimous & (scores * sign[:, None] <= 0).all(1)
        yield mode, base[:len(y)], known & blind[:len(y)], known & unanimous[:len(y)], abs(margin[:len(y)])


def metrics(flag, eligible, wrong, folds, groups):
    edit = flag & eligible
    nfix = int((edit & wrong).sum())
    nharm = int((edit & ~wrong).sum())
    signed = edit * np.where(wrong, 1, -1)
    return dict(fixed=nfix, harmed=nharm, net=nfix-nharm, orders=int(np.unique(groups[edit]).size),
                fold_net=[int(signed[folds == k].sum()) for k in range(8)])


def run():
    frame,y,g,fold,ids,_,_,seven,old = inputs()
    known, fresh = cohort(frame.iloc[:len(y)], y, fold)[2:]
    records = evidence(frame, ids, y, g, fold)
    names = list(records)
    probs = np.stack(list(records.values()), axis=1)
    # Nori is a regressor and can predict outside [0,1]. Clip uniformly before pooled log odds.
    raw, enriched = odds(probs[:, :, 0]), odds(probs[:, :, 1])
    delta = enriched - raw
    family = np.array([name.split('/')[0] for name in names])
    report = dict(parent=NAME, labeled_passengers=len(y), paired_views=names, primary='equal_family_update',
                  method='Fixed positive direction for every pair. Equal-weight logit increments within family and across families. No validation label, tuning, or selection of direction in any decision.',
                  validation='Frozen foundation scores all use 8 random held-order folds. Ordered reruns the receipt models and cohort construction only. Scope and target population can differ between the two views.',
                  limitations='Development labels have been reviewed previously. Inverse-feature TabICL uses three separately conditioned reconstructions. Correlated views share a backbone. Exploratory reach is an oracle diagnostic, not a deployable improvement.',
                  results={})
    store = {}
    for mode, base, blind, unanimous, margin in make_scopes(frame, ids, y, fold, seven, old, known):
        wrong = base != y
        if mode == 'random':
            assert (blind & wrong).sum() == 594 and (blind & ~wrong).sum() == 5271
        s = np.where(base, -1., 1.)[:, None]
        oriented = delta*s
        family_delta = np.column_stack([oriented[:, family==name].mean(1) for name in FAMILIES])
        family_end = np.column_stack([(enriched[:,family==name]*s).mean(1) for name in FAMILIES])
        alternatives = enriched*s > 0
        crossings = alternatives & (raw*s <= 0)
        flags = {
            'equal_family_update': family_delta.mean(1)>margin,
            'two_family_updates': (family_delta>margin[:,None]).sum(1)>=2,
            'two_family_endpoints': (family_end>0).sum(1)>=2,
            'any_alternative_endpoint': alternatives.any(1),
            'any_induced_crossing': crossings.any(1),
        }
        r = dict(eligible=int(blind.sum()), original_errors=int((blind&wrong).sum()),
                 original_correct=int((blind&~wrong).sum()),families={},features={},policies={})
        for j,name in enumerate(names):
            row = dict(induced_crossings=metrics(crossings[:,j],blind,wrong,fold,g),
                       absolute_dissent=metrics(alternatives[:,j],blind,wrong,fold,g))
            for key, mask in [('originally_wrong',blind&wrong),('originally_correct',blind&~wrong)]:
                v = oriented[mask,j]
                row[key]=dict(q25_median_q75_log_odds=np.quantile(v,[.25,.50,.75]).tolist(),
                              mean_log_odds=float(v.mean()),fraction_toward_reversal=float((v>0).mean()))
            r['features'][name] = row
        for j,name in enumerate(FAMILIES):
            shift = family_delta[:,j]
            r['families'][name]=dict(mean_shift_wrong=float(shift[blind&wrong].mean()),
                mean_shift_correct=float(shift[blind&~wrong].mean()),
                single_family_update=metrics(shift>margin,blind,wrong,fold,g))
        for key,flag in flags.items():
            r['policies'][key]={name:metrics(flag,m,wrong,fold,g) for name,m in
                                 [('blind',blind),('blind_fresh',blind&fresh),('all_seven',unanimous),('all_known',known)]}
        # Fixed ten percent review budget. Choose the weakest label-free confidence
        # within each held fold and class, so no fold calibrates another fold's model.
        risk = {
            'incumbent_margin_only': -margin,
            'incumbent_plus_equal_family_changes': family_delta.mean(1)-margin,
            'incumbent_plus_inverse_service_identity': oriented[:, names.index('TabICL/restore_dominant_service')]-margin,
        }
        r['review_weakest_decile'] = {}
        for name, uncertainty in risk.items():
            review = np.zeros(len(y), bool)
            for k in range(8):
                for label in (False, True):
                    rows = np.flatnonzero(blind & (fold == k) & (base == label))
                    if len(rows):
                        budget = int(np.ceil(.10 * len(rows)))
                        selected = np.argsort(-uncertainty[rows], kind='stable')[:budget]
                        review[rows[selected]] = True
            r['review_weakest_decile'][name] = metrics(review, blind, wrong, fold, g)
        r['non_opposed_by_any_alternative'] = int((blind&wrong&~alternatives.any(1)).sum())
        report['results'][mode] = r
        for name,arr in [('eligible',blind),('incumbent',base),('margin',margin),('primary',flags['equal_family_update'])]:
            store[mode+'_'+name] = arr
        print(mode,r['eligible'],r['original_errors'],{k:v['blind'] for k,v in r['policies'].items()},flush=True)
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(CACHE/'aligned.npz',ids=ids[:len(y)],y=y,fold=fold,views=np.array(names),probs=probs,**store)
    REPORT.write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':
    with threadpool_limits(1):
        run()
