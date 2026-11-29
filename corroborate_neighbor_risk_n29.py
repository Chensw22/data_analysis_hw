"""Test whether cross-booking error frequencies can select useful individual model objections."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, ROOT, count, data
from conditional_challenger_confidence_n29 import load_scores


def policies(b, confidence, neighborhood, pair, ranks, paths):
    # Use the underlying class scores throughout. None of the three challengers
    # is allowed to learn from labels of the neighbors used to estimate risk.
    orient = np.where(b, -1., 1.)
    pair_score = pair[:, 2] * orient
    rank_score = ranks[:, :, 1].mean(1) * orient
    path_score = paths[:, :, -1].mean(1) * orient
    opinions = np.c_[pair_score, rank_score, path_score]
    previous = np.c_[pair[:, 0], ranks[:, :, 0].mean(1), paths[:, 0, 2]] * orient[:, None]
    increment = ((opinions - previous > confidence[:, None]) & (opinions > 0)).any(1)
    many = (opinions > 0).sum(1) >= 2
    context, raw, forest = neighborhood.mean(axis=2).T
    return {'raw_majority': many, 'confidence_only': many & (context > .5),
            'learned_neighbors': many & (forest > .5), 'both_neighbors': many & (forest > .5) & (raw > .5),
            'new_information': many & increment & (forest > .5) & (raw > context)}


def run():
    frame, y, g, ids, folds, conf, base, masks, _ = data()
    n = len(y)
    report, store = {}, {}
    for mode, fold in folds.items():
        args = [load_scores(src, mode, ids, y, suffix) for src, suffix in [
            ('matched_error_neighborhoods', ''), ('paired_total_supervision', ''),
            ('local_fee_rank_contrasts', ''), ('tilted_learning_paths', '_raw')]]
        rules = policies(base[mode], conf, *args)
        wrong = base[mode][:n] != y
        report[mode] = {}
        for name, act in rules.items():
            row = {s: count(act[:n], m, wrong) for s, m in masks[mode].items()}
            row['test'] = int(act[n:].sum())
            report[mode][name] = row
            store[mode + '_' + name] = act
        print(mode, [(k, v['all'], v['hard']) for k, v in report[mode].items()], flush=True)
    out = ART / 'nov29_corroborate_neighbor_risk'
    out.mkdir(exist_ok=True)
    np.savez_compressed(out / 'aligned.npz', ids=ids, y=y, **store)
    (ROOT / 'reports/nov23_matched_learning_curve/corroborate_neighbor_risk.json').write_text(json.dumps(report, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(1):
        run()
