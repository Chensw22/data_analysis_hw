"""Compare probability triggers with three error mechanisms on the full passenger roster."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import FEES, ROOT, count
from competing_manifest_triggers_n30 import OUT as TRIGGERS, decisions
from joint_booking_interactions_n30 import OUT as BOOKING
from map_broad_rescue_overlap_n30 import opinion_panels, restore
from three_tied_releases_n30 import data


def prior_votes(frame, fold, tag, ids, y, parent):
    full = np.ones(len(ids), bool)
    age = frame.Age.notna().to_numpy()
    sources = [('matched_field_decision_fragility', (1,), full),
               ('learn_manifest_age_boundaries', (3,), age),
               ('spending_eligibility_by_life_stage', (1, 1), age)]
    votes = []
    for folder, idx, eligible in sources:
        raw = restore('nov30_'+folder, tag, fold, ids, y, full).mean(1)
        score = raw[(slice(None), *idx)]
        votes.append(eligible & (score*np.where(parent, -1., 1.) > 0))
    return np.column_stack(votes)


def run():
    f, y, _, ids, folds, conf, parent, masks, _, _ = data()
    n = len(y)
    with np.load(BOOKING/'aligned.npz') as z:
        np.testing.assert_array_equal(z['ids'], ids)
        blind = z['blind']
    _, old = opinion_panels(f, y, ids, folds, parent, blind, f[FEES].gt(0).any(axis=1).to_numpy())
    quiet = blind[:n] & ~old[0][:n].any(1) & ~old[1][:n].any(1)
    outputs, trigger, priors = {}, {}, {}
    full = np.ones(len(ids), bool)
    for tag, fold in folds.items():
        b = parent[tag]
        signs = prior_votes(f, fold, tag, ids, y, b)
        raw = restore(TRIGGERS.name, tag, fold, ids, y, full)
        trigger[tag] = decisions(raw, b, conf)['both_directions']
        priors[tag] = signs
        flags = {'trigger_alone': trigger[tag],
                 'with_any_previous': trigger[tag] & signs.any(1),
                 'with_two_previous': trigger[tag] & (signs.sum(1) >= 2)}
        zone = dict(all=masks[tag]['all'], new=masks[tag]['new_orders'], silent=quiet)
        outputs[tag] = {k: dict(test=int(flag[n:].sum()),
                            **{s:count(flag[:n],mask,b[:n] != y) for s,mask in zone.items()})
                        for k,flag in flags.items()}
    rt = trigger['random'][:n] & trigger['ordered'][:n]
    prev = priors['random'][:n] & priors['ordered'][:n]
    wrong = parent['random'][:n] != y
    assert (wrong & quiet).sum() == 554
    assert count(prev.any(1), quiet, wrong) == dict(fixed=27, harmed=305)
    outputs['local_repeated_silent'] = {
        k:count(mask,quiet,wrong) for k,mask in
        dict(trigger_only=rt & ~prev.any(1), both=rt & prev.any(1), either=rt | prev.any(1),
             previous_only=~rt & prev.any(1)).items()}
    outputs['method'] = ('Direct preexisting field-fragility, learned-age and age-service votes are compared with '
        'the two outcome encodings of the trigger model. Within each fold compare confirmation by one or two '
        'different preexisting families across all replayable passengers. For the silent inventory count '
        'overlap only if the same family objected on both local protocols. No test outcomes used.')
    print(outputs,flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/intersect_manifest_triggers_n30.json').write_text(json.dumps(outputs, indent=2)+'\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
