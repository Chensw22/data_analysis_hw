"""Check which errors two whole-roster learners can consistently correct together."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import FEES, ROOT, count
from boost_residual_projections_d01 import OUT as OBLIQUE
from distill_disagreement_between_manifest_views_d01 import OUT as DISTILLED
from scored_missing_receipts_d01 import load

REPORT = ROOT / 'reports/nov23_matched_learning_curve/audit_full_roster_correction_overlap_d01.json'


def run():
    ids, y, parent, known, later, common, persistent, _ = load()
    n = len(y)
    corrections = {}
    for name, path, field in [
        ('oblique', OBLIQUE / 'actions.npz', 'adaptive_only'),
        ('distillation', DISTILLED / 'aligned.npz', 'incremental'),
    ]:
        with np.load(path) as archive:
            for key, value in (('ids', ids), ('y', y), ('parent', parent)):
                np.testing.assert_array_equal(archive[key], value)
            corrections[name] = archive[field]
    oblique, distilled = corrections.values()
    flags = dict(**corrections, either=oblique | distilled, both=oblique & distilled,
                 oblique_only=oblique & ~distilled, distillation_only=distilled & ~oblique)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{name}.csv') for name in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    active = frame[FEES].gt(0).to_numpy()
    party = frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    charge_types = active[:, [1, 2]].any(1).astype(int) + 2 * active[:, [0, 3, 4]].any(1)
    wrong = parent[:n] != y
    assert (known & common[:n] & wrong).sum() == 1281
    assert (known & persistent[:n] & wrong).sum() == 623

    def population(mask, local):
        eligible = mask[:n] & local
        return dict(known=int(eligible.sum()), wrong=int((eligible & wrong).sum()), test=int(mask[n:].sum()),
                    actions={name: count(v[:n], eligible, wrong) | {'test': int((v[n:] & mask[n:]).sum())}
                             for name, v in flags.items()})

    regions = dict(all=np.ones(len(ids), bool), common=common, persistent=persistent)
    results = {name: population(mask, known) for name, mask in regions.items()}
    results['reserved_later'] = population(regions['all'], later)
    results['common_by_booking_and_charge'] = {
        f'{size}_{charges}': population(common & (party == multi) & (charge_types == j), known)
        for size, multi in (('solo', False), ('multi', True))
        for j, charges in enumerate(('zero', 'retail_only', 'services_only', 'mixed'))
    }
    REPORT.write_text(json.dumps(dict(reference=59199611, scopes=results,
                                     method='Aligned passenger decisions, at least two booking partitions per learner. '
                                            'Each advance is compared with the current scored release and with the '
                                            'original learner before changing either training method. Cohort breakdown '
                                            'describes results and does not select an additional gate.'), indent=2) + '\n')
    for name in ('all', 'common', 'persistent', 'reserved_later'):
        print(name, results[name]['actions'], flush=True)


if __name__ == '__main__':
    run()
