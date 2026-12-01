"""Test smooth variation by berth location in how receipts and sleep predict errors."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from infer_track_aligned_cabin_residuals_d01 import berth_geometry, TAGS
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from six_scored_releases_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

OUT = ART / 'dec01_estimate_cabin_varying_receipt_effects'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/estimate_cabin_varying_receipt_effects_d01.json'
MODELS = ('receipt', 'location_additive', 'location_interaction', 'rotated_interaction')


def compact_receipts(frame, parent):
    fees = frame[FEES]
    amounts = fees.fillna(0).to_numpy()
    positive = amounts > 0
    retail = positive[:, [1, 2]].any(1)
    personal = positive[:, [0, 3, 4]].any(1)
    total = amounts.sum(1)
    balancing = (amounts[:, [1, 2]].sum(1) - amounts[:, [0, 3, 4]].sum(1)) / np.maximum(total, 1)
    sleep = frame.CryoSleep.eq(True).to_numpy()
    signals = np.column_stack([~(retail | personal) & parent, retail & personal & ~parent,
                               sleep, balancing, np.log1p(total) / 6])
    return signals


def locality(grid):
    # Triangular basis functions ensure that neighboring locations share weights.
    p = np.nan_to_num(grid, nan=-1.)
    centers = np.linspace(0, 1, 9)
    return np.maximum(0, 1 - 8 * abs(p[:, None] - centers))


def run():
    ids, y, parent, known, later, six, _ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')], ignore_index=True)
    np.testing.assert_array_equal(ids, frame.PassengerId)
    groups = frame.PassengerId.str[:4].astype(int).to_numpy()
    lane, rank, clock = berth_geometry(frame, groups)
    cab = frame.Cabin.str.split('/', expand=True)
    geo = pd.get_dummies(cab[[0, 2]].fillna('?'), dtype=float).to_numpy()
    own = pd.get_dummies(frame[['HomePlanet','Destination','CryoSleep']].fillna('?').astype(str),
                         dtype=float).to_numpy()
    receipt = compact_receipts(frame, parent)
    age = frame.Age.fillna(-1).to_numpy()
    size = pd.Series(groups).map(pd.Series(groups).value_counts()).to_numpy()
    with np.load(PANEL/'aligned.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        area = a['previous'] & a['unchallenged']
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as a:
        np.testing.assert_array_equal(a['ids'], ids)
        conf = a['conf']
    rot = clock.copy()
    rng = np.random.default_rng(120101)
    for track in np.unique(lane[lane!='?']):
        segment = lane == track
        rot[segment] = (rot[segment] + rng.uniform(.2,.8)) % 1.
    base = np.c_[parent, conf, own, geo, age, size, receipt]
    additive = np.c_[base, locality(rank), locality(clock)]
    # Keep exactly the same additive model under both interactions. Rotate only
    # the coordinates that are allowed to modify the outcome effect of receipts.
    tensors = [np.c_[additive, (locality(coords)[:,:,None] * receipt[:,None,:]).reshape(len(ids),-1)]
               for coords in (clock, rot)]
    wrong = y != parent[:n]
    late_groups = np.unique(groups[:n][later])
    early = known & ~np.isin(groups[:n], late_groups)
    def stats(flag):
        scopes = dict(all=known, shared=known&six[:n], persistent=known&area[:n], late=later,
                      zero_positive=known&receipt[:n,0].astype(bool), mixed_negative=known&receipt[:n,1].astype(bool))
        return {k:count(flag[:n],mask,wrong) for k,mask in scopes.items()} | {'test':int(flag[n:].sum())}
    result = {}
    flags = []
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        fold = groups*4//(groups.max()+1) if tag=='contiguous' else allocation(groups,tag,4)
        scores = np.empty((len(ids),len(MODELS)))
        for k in range(4):
            train = np.flatnonzero(early & (fold[:n]!=k))
            query = np.flatnonzero(fold==k)
            assert not np.isin(groups[train], groups[query]).any()
            for j, features in enumerate((base,additive,*tensors)):
                scores[query,j] = fit_offset(features,-conf,wrong,train,query)
        p = expit(scores)
        raw, location, actual, displaced = (scores>0).T
        profiles = (receipt[:,0]>0)|(receipt[:,1]>0)
        plans = dict(location_new=location&~raw, interaction_new=actual&~location,
                     interaction_placebo=displaced&~location,
                     mechanism_new=profiles&actual&~location&~raw&~displaced)
        flags.append(plans)
        result[tag] = dict(brier=np.square(p[:n][known]-wrong[known,None]).mean(0).tolist(),
                           correct=(parent[:n][known,None]^(scores[:n][known]>0) == y[known,None]).sum(0).tolist(),
                           actions={key:stats(v) for key,v in plans.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=scores,fold=fold,**plans)
    result['repeated'] = {key:stats(np.stack([p[key] for p in flags]).sum(0)>=2) for key in flags[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640, models=MODELS, results=result,
        method='Use fixed logistic offset confidence and common personal/receipt controls, then smooth additive '
               'location and effects that vary along the berth-to-booking clock. The rotated control shares the '
               'same additive coordinates and uses rotations only for interactions. No neighbor outcomes or '
               'later validation orders enter a fit. The historical anchor reused local research labels.'),indent=2)+'\n')
    print(result['repeated'])


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
