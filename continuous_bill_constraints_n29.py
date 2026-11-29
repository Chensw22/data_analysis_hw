"""Compare label models that permit or prohibit combining both continuous bill families."""
import json

import numpy as np
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count, tree
from coupled_service_champion_n29 import data
from coupled_service_families_n29 import design


def features(frame):
    context, _ = design(frame)
    amounts = frame[FEES].fillna(0).to_numpy()

    def family(columns):
        block = amounts[:, columns]
        total = block.sum(axis=1)
        return np.column_stack([np.log1p(block), np.log1p(total), (block > 0).sum(1),
                                block / np.maximum(total, 1)[:, None]])

    retail, personal = family([1, 2]), family([0, 3, 4])
    cut = context.shape[1]
    boundary = cut + retail.shape[1]
    x = np.column_stack([context, retail, personal])
    constraints = [list(range(boundary)), list(range(cut)) + list(range(boundary, x.shape[1]))]
    return x, constraints


def fit(x, constraints, y, train, query):
    scores = []
    for leaves in (9, 23):
        for allowed in (constraints, None):
            model = tree().set_params(num_leaves=leaves, interaction_constraints=allowed)
            model.fit(x[train], y[train])
            scores.append(model.predict(x[query], raw_score=True))
    return np.column_stack(scores)


def policies(scores, current, confidence):
    against = np.where(current, -1., 1.)[:, None]
    additive = scores[:, ::2] * against
    full = scores[:, 1::2] * against
    lift = full - additive
    return dict(full=(full > 0).all(1), additive=(additive > 0).all(1),
                both=((full > 0) & (additive > 0)).all(1),
                cross_family=((full > 0) & (lift > confidence[:, None])).all(1),
                additive_correction=((additive > 0) & (-lift > confidence[:, None])).all(1))


def run():
    frame, y, groups, ids, folds, confidence, current, masks, _ = data()
    n = len(y)
    x, constraints = features(frame)
    results, cache = {}, {}
    for tag, fold in folds.items():
        scores = np.empty((len(frame), 4))
        for k in range(9):
            train = np.flatnonzero(fold != k)
            query = np.flatnonzero(fold == k) if k < 8 else np.arange(n, len(frame))
            assert not np.isin(groups[train], frame.PassengerId.iloc[query].str[:4]).any()
            if tag == 'ordered' and k == 8:
                scores[query] = cache['random'][query]
            else:
                scores[query] = fit(x, constraints, y, train, query)
        cache[tag] = scores
        wrong = current[tag][:n] != y
        results[tag] = {}
        for name, change in policies(scores, current[tag], confidence).items():
            row = {scope: count(change[:n], mask, wrong) for scope, mask in masks[tag].items()}
            row['test'] = int(change[n:].sum())
            results[tag][name] = row
        print(tag, [(name, v['all'], v['hard'], v['test']) for name, v in results[tag].items()], flush=True)
    where = ART / 'nov29_continuous_bill_constraints'
    where.mkdir(exist_ok=True)
    np.savez_compressed(where / 'aligned.npz', ids=ids, y=y, **cache)
    path = ROOT / 'reports/nov23_matched_learning_curve/continuous_bill_constraints.json'
    path.write_text(json.dumps(results, indent=2) + '\n')


if __name__ == '__main__':
    with threadpool_limits(2):
        run()
