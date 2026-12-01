"""Calibrate allocation activity changes on the held bookings of each primary fit."""
import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from measure_berth_allocation_process_d01 import OUT as LAYOUT, TAGS, layout
from six_scored_releases_d01 import load
from transfer_receipt_sensitivity_to_leader_d01 import fit_offset

REPORT = ROOT / 'reports/nov23_matched_learning_curve/evaluate_allocation_process_offset_d01.json'


def run():
    ids,y,b,known,later,six,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group = frame.PassengerId.str[:4].to_numpy()
    _,_,assigned = layout(frame)
    charge = frame[FEES].gt(0).to_numpy()
    with np.load(ART/'nov30_tabicl_pair_evidence/reference.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        confidence = archive['conf']
    with np.load(PANEL/'aligned.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        np.testing.assert_array_equal(b,archive['parent'])
        quiet = archive['previous']&archive['unchallenged']
    wrong = b[:n]!=y
    early = np.r_[known&~later, np.zeros(len(ids)-n,bool)]
    assert not np.isin(group[early],group[:n][later]).any()
    section = dict(all=known,shared=known&six[:n],unopposed=known&quiet[:n],later=known&later)
    def tally(flag):
        return {key:count(flag[:n],scope,wrong) for key,scope in section.items()} | {
            'test':int(flag[n:].sum()),'test_unopposed':int((flag[n:]&quiet[n:]).sum())}
    results,masks = {},[]
    for tag in TAGS:
        with np.load(LAYOUT/f'{tag}.npz') as archive:
            np.testing.assert_array_equal(ids,archive['ids'])
            scores,fold = (archive[k] for k in ('scores','fold'))
        base,real,placebo = (scores*np.where(b,-1.,1.)[:,None]).T
        common = np.c_[b,confidence,base,charge.sum(1)]
        models = (common,np.c_[common,placebo-base],np.c_[common,real-base],np.c_[common,placebo-base,real-base])
        probabilities = np.full((len(ids),len(models)),np.nan)
        inner = allocation(group,tag+'activity-offset',3)
        for k in range(4):
            for j in range(3):
                learn = np.flatnonzero(early&assigned&(fold==k)&(inner!=j))
                query = np.flatnonzero(assigned&(fold==k)&(inner==j))
                assert not np.isin(group[learn],group[query]).any()
                for col,features in enumerate(models):
                    probabilities[query,col] = expit(fit_offset(features,-confidence,wrong,learn,query))
        assert np.isfinite(probabilities[assigned]).all()
        prior,sham,signal,combined = (probabilities>.5).T
        flags = dict(signal=signal, independent=signal & ~prior & ~sham,
                     corroborated=combined&signal, direction_confirmed=combined&signal&(real>base))
        masks.append(flags)
        results[tag] = dict(brier=((probabilities[:n][known&assigned[:n]]-wrong[known&assigned[:n],None])**2).mean(0).tolist(),
                            rules={key:tally(v) for key,v in flags.items()})
    results['repeated'] = {key:tally(np.stack([m[key] for m in masks]).sum(0)>=2) for key in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,method=
        'Use only other earlier bookings within each first-stage holdout to learn an offset on the archived '
        'champion confidence. Add either the change induced by real activity, by rotated activity, or both. '
        'All three same-order fits train on the original datasets and exclude their query groups. All later '
        'orders are omitted from every second-stage fit. Historical classifier and confidence were selected '
        'using the local label archive.'
    ),indent=2)+'\n')
    print(results['repeated'],flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
