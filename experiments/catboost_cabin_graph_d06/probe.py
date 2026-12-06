"""Probe the installed CatBoost ingestion path and visibility of unlabelled neighbors."""
import json
from pathlib import Path
import catboost
from catboost import CatBoostClassifier, CatBoostError, Pool
import numpy as np
import pandas as pd

REPORT = Path(__file__).resolve().parents[2] / 'reports/catboost_cabin_graph_d06'


def probe():
    n = 128
    r = np.arange(n)
    rng = np.random.default_rng(80)
    feature = rng.integers(0, 2, n)
    y = np.roll(feature, -1)
    x = [[str(i)] for i in feature]
    edges = np.column_stack([r, np.roll(r, -1)])
    def pool(table, *, labels=None, graph=None):
        return Pool(table, label=labels, graph=graph, feature_names=["value"], thread_count=1)
    packed = pool(x, labels=y, graph=edges.tolist())
    query = pool(x, graph=edges.tolist())
    reverse = pool(x, graph=edges[:, ::-1].tolist())
    f = query.get_features()
    np.testing.assert_array_equal(f[:, 1:], np.broadcast_to(y[:, None], (n, 3)))
    mask = np.arange(0, n, 2)
    np.testing.assert_array_equal(query.slice(mask.tolist()).get_features(), f[mask])
    np.testing.assert_array_equal(pool(x, labels=1-y, graph=edges.tolist()).get_features(), f)
    model = CatBoostClassifier(iterations=35, depth=2, learning_rate=.2, thread_count=1,
            bootstrap_type="No", allow_writing_files=False, verbose=False, random_seed=441)
    packed.set_group_id((r//8).tolist())
    model.fit(packed, eval_set=packed, use_best_model=False)
    real = model.predict_proba(query)[:,1]
    wrong = model.predict_proba(reverse)[:,1]
    np.testing.assert_array_equal(real[mask], model.predict_proba(query.slice(mask.tolist()))[:,1])
    assert ((real>=.5)==y).all() and not ((wrong>=.5)==y).all()
    external = np.arange(0,n,2)
    held = np.arange(1,n,2)
    masked = np.zeros(n, dtype=int)
    masked[external] = y[external]
    training = pool(x, labels=masked, graph=edges.tolist()).slice(external.tolist())
    training.set_group_id((external//8).tolist())
    independent = CatBoostClassifier(iterations=35, depth=2, learning_rate=.2, thread_count=1,
            bootstrap_type="No", allow_writing_files=False, verbose=False, random_seed=441)
    independent.fit(training)
    held_correct=int(np.sum((independent.predict_proba(query.slice(held.tolist()))[:,1]>=.5)==y[held]))
    assert held_correct==len(held)
    try:
        model.predict_proba(pool(x))
    except CatBoostError as exc:
        no_graph = str(exc)
    else:
        raise AssertionError("Expected graph-dependent splits to require their input.")
    ingestion = {}
    for key, obj in (("numpy_float32", feature[:,None].astype("f")), ("pandas_float", pd.DataFrame(feature.astype(float)))):
        try:
            pool(obj, labels=y, graph=edges.tolist())
        except CatBoostError as exc:
            ingestion[key] = str(exc)
        else:
            ingestion[key] = "accepted"
    # Nodes with more than one neighbor distinguish the three reducers.
    mixed = pool([[str(v)] for v in (50,2,6,20,36)], graph=[[0,1],[0,3],[1,4]])
    m = mixed.get_features()
    np.testing.assert_array_equal(m[0,1:], [11,2,20])
    return dict(catboost=catboost.__version__,native_feature_names=query.get_feature_names(),integer_cycle=n,independent_alternating_row_holdout_correct=held_correct,
        oriented_correct=int(((real>=.5)==y).sum()),reversed_correct=int(((wrong>=.5)==y).sum()),
        reversed_hard_changes=int(np.sum((real>=.5)!=(wrong>=.5))),external_neighbors_read=len(mask),
        label_free_query=True,label_inversion_changes_aggregate=False,no_graph_error=no_graph,
        installed_ingestion=ingestion,three_reducers=m[0,1:].tolist(),
        isolated_native_values=[str(v) for v in m[2,1:]],slice_keeps_full_graph=True)

if __name__=='__main__':
    value=probe()
    (REPORT/'probe.json').write_text(json.dumps(value,indent=2)+'\n')
    print(value)
