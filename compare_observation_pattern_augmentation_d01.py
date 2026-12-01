"""Measure what training on realistic observation masks adds to a missing-aware tree."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from audit_geographic_repairs_by_passenger_d01 import stable
from blind_neural_kernel_benchmark_d01 import allocation
from estimate_cabin_varying_receipt_effects_d01 import OUT as INTERACTION
from infer_track_aligned_cabin_residuals_d01 import OUT as RESIDUAL, TAGS as GEOGRAPHY_TAGS
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from measure_berth_allocation_process_d01 import OUT as QUEUE, TAGS as QUEUE_TAGS
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_compare_observation_pattern_augmentation'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_observation_pattern_augmentation_d01.json'
REGISTRATION = ['HomePlanet', 'CryoSleep', 'Destination', 'VIP']
FIELDS = [*REGISTRATION, 'Age', 'Cabin', *FEES]
TAGS = ('observation-38719', 'observation-71917', 'contiguous')
MODELS = ('native_missing', 'observed_joint_masks', 'shuffled_joint_masks')


def encode(raw, peer, rows, masks=None):
    fields = raw.iloc[rows].copy()
    for col, field in enumerate(FIELDS):
        if masks is not None:
            fields.loc[masks[:, col], field] = np.nan
    fees = fields[FEES]
    amounts = fees.fillna(0).to_numpy()
    total = amounts.sum(1)
    age = fields.Age.to_numpy()
    cabin = fields.Cabin.str.split('/', expand=True).reindex(columns=range(3))
    blocks = [fields[col].cat.codes.to_numpy() for col in REGISTRATION]
    blocks.extend([age, np.isnan(age), cabin[0].map({k: v for v, k in enumerate('ABCDEFGT')}),
                   cabin[2].map({'P': 0, 'S': 1}), pd.to_numeric(cabin[1])])
    blocks.extend([np.log1p(amounts), fees.isna(), amounts>0, np.log1p(total),
                   amounts/np.maximum(total[:, None],1), peer[rows]])
    return np.column_stack(blocks).astype(float)


def shuffled_patterns(patterns, rng):
    """Perform degree-preserving swaps of two rows and two different columns."""
    shuffled = patterns.copy()
    for a, b in rng.integers(len(patterns), size=(len(patterns)*8, 2)):
        first = np.flatnonzero(shuffled[a] & ~shuffled[b])
        second = np.flatnonzero(shuffled[b] & ~shuffled[a])
        if len(first) and len(second):
            j, k = rng.choice(first), rng.choice(second)
            shuffled[a, j], shuffled[b, j] = False, True
            shuffled[b, k], shuffled[a, k] = False, True
    np.testing.assert_array_equal(shuffled.sum(0), patterns.sum(0))
    np.testing.assert_array_equal(shuffled.sum(1), patterns.sum(1))
    return shuffled


def geography_quiet(ids, y, parent):
    with np.load(PANEL/'aligned.npz') as archive:
        np.testing.assert_array_equal(archive['ids'], ids)
        np.testing.assert_array_equal(archive['parent'], parent)
        old_quiet = archive['previous'] & archive['unchallenged']
    definitions = [(RESIDUAL, GEOGRAPHY_TAGS, 'within_track'),
                   (RESIDUAL, GEOGRAPHY_TAGS, 'new_aligned'),
                   (QUEUE, QUEUE_TAGS, 'changed_only_actual'),
                   (INTERACTION, GEOGRAPHY_TAGS, 'interaction_new')]
    objection = np.logical_or.reduce([stable(folder,tags,key,ids,y) for folder,tags,key in definitions])
    return old_quiet & ~objection


def run():
    ids, y, parent, known, later, common, _ = load()
    n = len(y)
    raw = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, raw.PassengerId)
    peer = matrices(raw)[-1]
    groups = raw.PassengerId.str[:4].astype(int).to_numpy()
    raw = raw[FIELDS].copy()
    for field in REGISTRATION:
        raw[field] = raw[field].astype('category')
    absent = raw.isna().to_numpy()
    complete = ~absent.any(1)
    registered = absent[:, :len(REGISTRATION)+2].any(1)
    charges = absent[:, -len(FEES):].any(1)
    wrong = parent[:n] != y
    quiet = geography_quiet(ids, y, parent)
    assert int((quiet[:n] & known & wrong).sum()) == 624
    assert int((common[:n] & known & wrong).sum()) == 1289
    late_group = np.unique(groups[:n][later])
    early = ~np.isin(groups[:n], late_group)
    indices = np.arange(len(ids))
    natural = encode(raw, peer, indices)
    scope = dict(all=np.ones(len(ids),bool), complete=complete, any_missing=~complete,
                 registration_or_cabin=registered, charges=charges, common=common,
                 common_incomplete=common&~complete, persistent=quiet,
                 persistent_incomplete=quiet&~complete)
    def tally(flag):
        return {name:dict(**count(flag[:n], known & mask[:n], wrong),
                          late=count(flag[:n], later & mask[:n], wrong),
                          test=int((flag[n:] & mask[n:]).sum())) for name,mask in scope.items()}
    OUT.mkdir(exist_ok=True)
    results, actual_flags = {}, []
    for tag in TAGS:
        folds = groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups, tag, 4)
        p = np.full((len(ids), 3), np.nan)
        perturb = np.full((len(ids), 3), np.nan)
        for k in range(4):
            train = np.flatnonzero(early & (folds[:n]!=k))
            query = np.flatnonzero(folds==k)
            assert not np.isin(groups[train], groups[query]).any()
            rng = np.random.default_rng(82461+k)
            clean_train = train[complete[train]]
            mask_pool = absent[train[~complete[train]]]
            draws = mask_pool[rng.integers(len(mask_pool),size=len(clean_train))]
            distorted = shuffled_patterns(draws, rng)
            synthetic = [encode(raw,peer,clean_train,mask) for mask in (draws, distorted)]
            # Keep overall effective training weight fixed. Actual training rows
            # and artificial versions of complete rows receive equal weights.
            natural_weights = np.ones(len(train) + len(clean_train)) * (len(train)/(len(train)+len(clean_train)))
            models = [boost().fit(natural[train],y[train])]
            for extra in synthetic:
                models.append(boost().fit(np.vstack([natural[train], extra]),
                                          np.r_[y[train], y[clean_train]], sample_weight=natural_weights))
            complete_query = query[complete[query]]
            test_masks = mask_pool[rng.integers(len(mask_pool), size=len(complete_query))]
            test_features = encode(raw, peer, complete_query, test_masks)
            np.testing.assert_array_equal(
                np.isnan(test_features[:, -peer.shape[1]:]), np.isnan(peer[complete_query]))
            for j, model in enumerate(models):
                p[query,j] = model.predict_proba(natural[query])[:,1]
                perturb[complete_query,j] = model.predict_proba(test_features)[:,1]
        assert np.isfinite(p).all() and np.isfinite(perturb[complete]).all()
        voted = (p >= .5) != parent[:, None]
        plain, joint, shuffled = voted.T
        flags = dict(joint_direct=joint,
                     joint_new=(~complete) & joint & ~plain,
                     joint_new_beyond_shuffled=(~complete) & joint & ~plain & ~shuffled,
                     shuffled_new=(~complete) & shuffled & ~plain)
        actual_flags.append(flags)
        observed_correct = p[:n] >= .5
        artificial_correct = perturb[:n] >= .5
        selected = known & complete[:n]
        results[tag] = dict(natural_correct={name:int(((observed_correct[:,i]==y)&known).sum())
                                           for i,name in enumerate(MODELS)},
                            complete_rows=int(selected.sum()),
                            complete_natural_correct=((observed_correct==y[:,None])&selected[:,None]).sum(0).tolist(),
                            complete_artificially_masked_correct=((artificial_correct==y[:,None])&selected[:,None]).sum(0).tolist(),
                            actions={key:tally(mask) for key,mask in flags.items()})
        np.savez_compressed(OUT/f'{tag}.npz', ids=ids,y=y,p=p,synthetic=perturb,folds=folds,**flags)
    report = dict(reference=59194640, models=MODELS, population=tally(np.ones(len(ids),bool)),
                  results=results, repeated={key:tally(np.stack([v[key] for v in actual_flags]).sum(0)>=2)
                                             for key in actual_flags[0]},
                  method='Copy the joint missingness mask from naturally incomplete outer-training rows to '
                         'complete rows. Control masks retain each row and column count via random degree-preserving '
                         'swaps. All model fitting excludes later orders and outer-query orders. The same '
                         'naturally complete query rows are also rescored after applying an independent mask '
                         'sample from the outer-training pool. Peer features use only other party members.')
    REPORT.write_text(json.dumps(report, indent=2)+'\n')
    for name, result in results.items():
        print(name, result['natural_correct'], result['complete_natural_correct'],
              result['complete_artificially_masked_correct'])
    print('missing from common/persistent:', dict((k, report['population'][k]) for k in
                                                  ['common_incomplete','persistent_incomplete']))
    print('repeated new beyond shuffled:', report['repeated']['joint_new_beyond_shuffled'])


if __name__=='__main__':
    with threadpool_limits(1):
        run()
