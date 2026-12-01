"""Compare coverage of the current persistent mistakes across recent learner families."""
import json

import numpy as np
import pandas as pd

from age_hazard_evidence_n29 import FEES, ROOT, count
from boost_residual_projections_d01 import OUT as OBLIQUE
from distill_disagreement_between_manifest_views_d01 import OUT as DISTILL
from fit_solo_variance_components_d01 import OUT as BAYES
from learn_receipt_token_relations_d01 import OUT as TOKENS
from marginalize_joint_behavior_states_d01 import OUT as BEHAVIOR
from orthogonalize_sleep_and_spending_d01 import OUT as RESIDUAL
from scored_missing_receipts_d01 import load
from train_booking_fields_for_accuracy_d01 import OUT as BOOKING
from transfer_aligned_booking_gradients_d01 import OUT as GRADIENT

REPORT = ROOT / 'reports/nov23_matched_learning_curve/compare_new_families_on_persistent_errors_d01.json'
SOURCES = (
    ('oblique_boosting', OBLIQUE / 'actions.npz', 'adaptive', 'adaptive_only'),
    ('view_distillation', DISTILL / 'aligned.npz', 'independent', 'calibration_specific'),
    ('booking_accuracy_field', BOOKING / 'aligned.npz', 'joint_accuracy', 'accuracy_and_edges'),
    ('gradient_transfer', GRADIENT / 'actions.npz', 'projected', 'added_projection'),
    ('bayesian_residual', BAYES / 'actions.npz', 'adaptive', 'adaptive_only'),
    ('behavior_residuals', RESIDUAL / 'aligned.npz', 'partial', 'two_adjustments'),
    ('latent_behavior_states', BEHAVIOR / 'actions.npz', 'joint', 'joint_only'),
    ('receipt_attention', TOKENS / 'actions.npz', 'linked', 'linked_only'),
)


def run():
    ids, y, parent, known, late, common, persistent, _ = load()
    n = len(y)
    full, distinct = [], []
    for name, path, primary, specific in SOURCES:
        with np.load(path) as packet:
            for key, expected in (('ids', ids), ('y', y), ('parent', parent)):
                np.testing.assert_array_equal(packet[key], expected)
            primary_moves, specific_moves = packet[primary], packet[specific]
            assert primary_moves.dtype == specific_moves.dtype == bool
            assert primary_moves.shape == specific_moves.shape == ids.shape
            assert not (specific_moves & ~primary_moves).any(), name
            full.append(primary_moves)
            distinct.append(specific_moves)
    frame = pd.concat([pd.read_csv(ROOT / 'data/raw' / f'{name}.csv') for name in ('train', 'test')], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    active = frame[FEES].gt(0).to_numpy()
    solo = ~frame.PassengerId.str[:4].duplicated(keep=False).to_numpy()
    mixed = frame.CryoSleep.eq(False).to_numpy() & active[:, [1, 2]].any(1) & active[:, [0, 3, 4]].any(1)
    zero = frame.CryoSleep.eq(True).to_numpy() & ~active.any(1)
    wrong = parent[:n] != y
    areas = dict(all=np.ones(len(ids), bool), common=common, persistent=persistent,
                 persistent_solo=persistent & solo, persistent_multi=persistent & ~solo,
                 persistent_solo_mixed_awake=persistent & solo & mixed,
                 persistent_solo_zero_sleep=persistent & solo & zero)
    assert int((known & areas['persistent'][:n] & wrong).sum()) == 623
    assert int((known & areas['persistent_solo'][:n] & wrong).sum()) == 406
    needed = int(np.floor(.85 * known.sum()) + 1 - (known & ~wrong).sum())

    def inventory(mask, local, bank):
        scope = local & mask[:n]
        pool = np.count_nonzero(bank, axis=0)
        at_least = [1, 2, 3, 4, len(bank)]
        return dict(errors=int((scope & wrong).sum()), correct=int((scope & ~wrong).sum()),
                    families={meta[0]: count(v[:n], scope, wrong) | {'test': int((v[n:] & mask[n:]).sum())}
                              for meta, v in zip(SOURCES, bank, strict=True)},
                    agreeing={str(m): count(pool[:n] >= m, scope, wrong) | {'test': int(((pool[n:] >= m) & mask[n:]).sum())}
                              for m in at_least})

    result = {}
    for key, bank in (('direct', np.stack(full)), ('specific', np.stack(distinct))):
        result[key] = {name: inventory(mask, known, bank) for name, mask in areas.items()}
        result[key]['later'] = inventory(areas['all'], late, bank)
    report = dict(reference=59199611, comparison_size=int(known.sum()), extra_correct_for_strict_85=needed,
                  scopes=result, method='Align each learner’s repeated full predictions and its repeated '
                  'novel changes compared with that learner’s matched controls. Presence does not imply '
                  'independence of the eight methods as they share data. The number of errors covered at '
                  'least once is an oracle ceiling for these frozen changes. Choosing corrections using '
                  'true labels is diagnostic. All method comparisons keep the scored actual prediction '
                  'as reference and count harms on people it predicts correctly.')
    REPORT.write_text(json.dumps(report, indent=2) + '\n')
    for key, scopes in result.items():
        for name, area in scopes.items():
            print(key, name, area['errors'], area['agreeing']['1'], area['agreeing']['2'], flush=True)


if __name__ == '__main__':
    run()
