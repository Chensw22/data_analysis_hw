"""Trace which persistent errors still receive no repeated objection, using separate outcome and damage counts."""
import json

import numpy as np

from adjudicate_tied_release_objections_n29 import evidence
from age_hazard_evidence_n29 import ART, FEES, ROOT
from exceptional_service_gap_n29 import features
from tied_cabin_age_releases_n29 import data


def restore(folder, tag, fold, ids, key, eligible=None):
    samples = []
    for k in range(8):
        h = np.flatnonzero(fold == k)
        if eligible is not None:
            h = h[eligible[h]]
        with np.load(ART / ('nov29_' + folder) / f'{tag}_{k}.npz') as z:
            np.testing.assert_array_equal(z['ids'], ids[h])
            if k == 0:
                out = np.zeros((len(fold), *z[key].shape[1:]))
            out[h] = z[key]
            samples.extend(h)
    expected = np.arange(len(fold)) if eligible is None else np.flatnonzero(eligible[:len(fold)])
    np.testing.assert_array_equal(np.sort(samples), expected)
    return out


def repeated_objections(f, y, ids, folds, conf, base, masks, solo, same):
    n = len(y)
    paid = f[FEES].gt(0).any(axis=1).to_numpy()
    _, top, _, eligible = features(f)
    core = (base['random'][:n] == base['ordered'][:n])
    banks = {}
    for tag, fold in folds.items():
        core &= masks[tag]['hard'] & same[tag][:n]
        incumbent = base[tag]
        side = np.where(incumbent[:n], -1., 1.)
        old = evidence(tag, incumbent, ids, y, conf, paid, solo)[0][:n]
        three = restore('independent_order_panels', tag, fold, ids, 'raw')[:, :, 0].mean(1) * side > 0
        companion = restore('learned_travel_companions', tag, fold, ids, 'scores')[:, :, 1].mean(1) * side > 0
        gap = restore('exceptional_service_gap', tag, fold, ids, 'scores', eligible)[:, 2] * side > 0
        banks[tag] = np.c_[old, three, companion, gap]
    repeated = banks['random'] & banks['ordered']
    return core, repeated


def run():
    f, y, g, ids, folds, conf, base, masks, solo, same = data()
    n = len(y)
    paid = f[FEES].gt(0).any(axis=1).to_numpy()
    _, top, _, _ = features(f)
    core, repeated = repeated_objections(f, y, ids, folds, conf, base, masks, solo, same)
    initial = repeated[:, :4].any(1)
    any_new = repeated[:, 4:].any(1)
    wrong = y != base['random'][:n]
    assert (core & wrong).sum() == 828
    groups = dict(all=core, zero=~paid[:n], neglected_charge=paid[:n] & np.isin(top[:n], [0,3,4]),
                  retail=paid[:n] & np.isin(top[:n], [1,2]), solo=solo[:n])
    state = dict(earlier=initial, added=~initial & any_new, reached=initial | any_new, no_repeat=~(initial | any_new))
    result = {}
    for name, use in groups.items():
        mask = use & core
        result[name] = {}
        for k, flag in state.items():
            included = mask & flag
            result[name][k] = dict(original_errors=int((included & wrong).sum()),
                originally_correct=int((included & ~wrong).sum()),
                missed_transported=int((included & wrong & y).sum()),
                missed_not_transported=int((included & wrong & ~y).sum()))
        print(name, result[name], flush=True)
    (ROOT/'reports/nov23_matched_learning_curve/remaining_shared_misses_after_panels.json').write_text(json.dumps(
        dict(results=result, definition='One and the same challenger opposes the parent in both held-booking protocols. Initial challengers: shared-state, residual bill, cabin bill, age. Additional: average of disjoint joint-state banks, learned-companion augmented classifier, exceptional-service-gap class density. These opposing sets are descriptive upper bounds on which errors a selector could rescue. The same rule also opposes many original correct decisions; no per-test labels enter.'), indent=2)+'\n')


if __name__ == '__main__':
    run()
