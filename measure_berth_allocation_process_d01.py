"""Test label-free arrival patterns in each cabin allocation lane against the real release."""
import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from blind_neural_kernel_benchmark_d01 import allocation
from map_new_models_across_all_shared_misses_d01 import OUT as PANEL
from nested_consensus_error_students_n30 import boost
from paired_view_interactions_n28 import matrices
from six_scored_releases_d01 import load

OUT = ART / 'dec01_measure_berth_allocation_process'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/measure_berth_allocation_process_d01.json'
TAGS = ('berth-queue-80339', 'berth-queue-19739', 'contiguous')
WINDOWS = (16, 64, 256)


def lane_activity(events, at):
    """Count other bookings, never the focal booking, on either side of each query."""
    left = np.searchsorted(events, at, side='left')
    right = np.searchsorted(events, at, side='right')
    past = np.where(left > 0, at - events[np.maximum(left - 1, 0)], np.nan)
    future = np.where(right < len(events), events[np.minimum(right, len(events)-1)] - at, np.nan)
    counts = []
    for width in WINDOWS:
        before = left - np.searchsorted(events, at-width, side='left')
        after = np.searchsorted(events, at+width, side='right') - right
        counts.append((before, after))
    # Scale the short-run interarrival distances by the available lane's longer-run rate.
    broad_rate = (counts[-1][0] + counts[-1][1] + 1) / (2*WINDOWS[-1])
    return np.column_stack([np.log1p(past*broad_rate), np.log1p(future*broad_rate),
                            *[np.log((b+.5)/(a+.5)) for a,b in counts],
                            *[np.log1p((a+b)/(2*width*broad_rate))
                              for (a,b),width in zip(counts[:-1],WINDOWS[:-1],strict=True)]])


def layout(frame):
    fields = frame.Cabin.str.split('/', expand=True)
    lane = (fields[0]+fields[2]).fillna('?').to_numpy(str)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    x = np.full((len(frame), 28), np.nan)
    for zone in sorted(set(lane)-{'?'}):
        members = np.flatnonzero(lane == zone)
        peers = (zone, zone[0]+('P' if zone[1]=='S' else 'S'), zone[0], '?')
        mask = [lane==peers[0],lane==peers[1],np.char.startswith(lane,peers[2]),lane==peers[3]]
        # Treat the other side, the whole deck, and missing-cabin orders as
        # separate processes observed on the same booking clock.
        blocks = [lane_activity(np.unique(group[m]),group[members])
                  if m.any() else np.full((len(members),7),np.nan) for m in mask]
        x[members] = np.column_stack(blocks)
    control = np.full_like(x,np.nan)
    for zone in sorted(set(lane)-{'?'}):
        rows = np.flatnonzero(lane==zone)
        unique, index, inverse = np.unique(group[rows],return_index=True,return_inverse=True)
        np.testing.assert_allclose(x[rows],x[rows[index[inverse]]], equal_nan=True)
        # Rotate whole allocation-process vectors among occupied bookings
        # within the same quarter of the voyage and one cabin allocation lane.
        for sector in np.array_split(np.arange(len(unique)),4):
            donor = np.roll(sector,max(1,len(sector)//3))
            mapping = dict(zip(sector,donor,strict=True))
            use = np.flatnonzero(np.isin(inverse,sector))
            transplanted = np.array([mapping[i] for i in inverse[use]],int)
            control[rows[use]] = x[rows[index[transplanted]]]
    return x, control, lane!='?'


def run():
    ids,y,base,known,later,six,_ = load()
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(ids,frame.PassengerId)
    group = frame.PassengerId.str[:4].astype(int).to_numpy()
    with np.load(PANEL/'aligned.npz') as archive:
        np.testing.assert_array_equal(ids,archive['ids'])
        np.testing.assert_array_equal(base,archive['parent'])
        quiet = archive['previous'] & archive['unchallenged']
    activity,control,assigned = layout(frame)
    ordinary = np.column_stack(matrices(frame) + [group[:,None]/group.max()])
    features = [ordinary,np.column_stack([ordinary,activity]),np.column_stack([ordinary,control])]
    payment = frame[FEES].gt(0)
    has_service = payment.iloc[:,[0,3,4]].any(axis=1).to_numpy()
    has_retail = payment.iloc[:,[1,2]].any(axis=1).to_numpy()
    scope = dict(all=np.ones(len(ids),bool),shared=six,unopposed=quiet,
                 unopposed_zero=quiet & ~(has_service|has_retail) & base,
                 unopposed_mixed=quiet & has_service & has_retail & ~base)
    wrong = base[:n]!=y
    def stats(flag):
        return {key:dict(**count(flag[:n],known&m[:n],wrong),late=count(flag[:n],later&m[:n],wrong),
                   test=int((flag[n:]&m[n:]).sum())) for key,m in scope.items()}
    results,masks = {},[]
    OUT.mkdir(exist_ok=True)
    for tag in TAGS:
        fold = group*4//(group.max()+1) if tag=='contiguous' else allocation(group,tag,4)
        score = np.full((len(ids),3),np.nan)
        for k in range(4):
            t = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(group[t],group[q]).any()
            for j,x in enumerate(features):
                score[q,j] = boost().fit(x[t],y[t]).predict(x[q],raw_score=True)
        assert np.isfinite(score).all()
        baseline,actual,sham = ((score>=0)!=base[:,None]).T
        flags = dict(actual=assigned&actual,new=assigned&actual&~baseline,
                     changed_only_actual=assigned&actual&~baseline&~sham)
        masks.append(flags)
        results[tag] = dict(native_accuracy=((score[:n][known]>=0)==y[known,None]).mean(0).tolist(),
                            actions={k:stats(v) for k,v in flags.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,scores=score,fold=fold,**flags)
    repeated = {k:np.stack([m[k] for m in masks]).sum(0)>=2 for k in masks[0]}
    results['repeated'] = {k:stats(v) for k,v in repeated.items()}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results,population=stats(assigned),method=
        'Measure label-free cabin allocation arrival gaps, short-run counts and before/after imbalances '
        'in the occupied lane, opposite side, entire deck, and missing-cabin stream. Evaluate each at the '
        'passenger booking coordinate, excluding the entire focal booking in every stream. Train three '
        'identical gradient-boosted models on other whole bookings: raw passenger fields and booking order; '
        'those inputs plus real activity; and those inputs plus vectors rotated among occupied bookings in '
        'the same lane and quarter. Training and submission manifest fields are used without query outcomes.'
    ),indent=2)+'\n')
    print({k:{s:v[s] for s in ('all','shared','unopposed')} for k,v in results['repeated'].items()},flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
