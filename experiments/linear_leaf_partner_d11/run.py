"""One fixed linear-leaf LightGBM against the exact cached constant-leaf fit."""
from pathlib import Path
import json
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.lightgbm_partner_d11.run import frame_for_lightgbm, PARAMS as CONSTANT_PARAMS
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from kaggle_workflow import sha256
from online_iteration_d11 import freeze, replay

OUT = ROOT / 'artifacts/linear_leaf_partner_d11'
REPORT = ROOT / 'reports/linear_leaf_partner_d11'
CONTROL = ROOT / 'artifacts/lightgbm_partner_d11'
TRANSFER = .5
PARAMS = CONSTANT_PARAMS | dict(linear_tree=True, linear_lambda=5)


def leaf_statistics(model):
    leaves = []
    for tree in model.dump_model()['tree_info']:
        stack = [tree['tree_structure']]
        while stack:
            node = stack.pop()
            if 'split_index' in node:
                stack.extend((node['left_child'], node['right_child']))
            else:
                leaves.append(node)
    slopes = [v for leaf in leaves for v in leaf.get('leaf_coeff', [])]
    assert slopes and np.isfinite(slopes).all()
    return dict(leaves=len(leaves), leaves_with_linear_features=sum(bool(x.get('leaf_features')) for x in leaves),
                coefficients=len(slopes), nonzero_coefficients=int(np.count_nonzero(slopes)),
                coefficient_range=[float(min(slopes)), float(max(slopes))])


def main():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, parent, _, _ = load()
    frame, truth, groups, order, vocabulary, missing = frame_for_lightgbm()
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(truth, y)
    baseline = json.loads((ROOT / 'reports/lightgbm_partner_d11/results.json').read_text())
    assert baseline['protocol']['settings'] == CONSTANT_PARAMS
    assert baseline['protocol']['category_vocabulary'] == vocabulary
    assert baseline['protocol']['missing_counts'] == missing
    assert baseline['protocol']['fields'] == list(frame)
    assert baseline['protocol']['source_sha256'] == sha256(ROOT / 'experiments/lightgbm_partner_d11/run.py')
    protocol = dict(
        reference='59446939',
        hypothesis='Learn numerical linear relationships within each tree leaf instead of constant values, under the same 25 input fields and fixed boosting budget.',
        novelty='run_027 tested old v34 contrast features plus a spatial expert, 700 trees and inner selection of linear_lambda 1/10/100. No cached current 25-field fixed-500-tree linear_lambda=5 fit was found.',
        settings=PARAMS, lightgbm_version=lgb.__version__, fields=list(frame), categorical=list(vocabulary),
        category_vocabulary=vocabulary, missing_counts=missing,
        preprocessing='Exactly the existing constant-leaf control: native NaN preserved, shared categorical vocabulary, no imputation, scaling or extra columns.',
        native_support=dict(source='https://raw.githubusercontent.com/microsoft/LightGBM/master/include/LightGBM/config.h',
                            finding='Official linear_tree documentation supports missing values encoded as NaN. Categorical fields select splits; only numerical split-path features enter leaf linear models. Rescaling is recommended, not required; this matched input comparison keeps raw production units.'),
        release='Full fit first, only existing fold4 diagnostic. Fixed 0.5*(logit(linear)-logit(cached constant)) added to original best. No parameter or weight search; the constant model is verified by fresh predictions but not retrained.',
        source_sha256=sha256(Path(__file__)),
        feature_source_sha256=sha256(ROOT / 'experiments/lightgbm_partner_d11/run.py'),
        control_results_sha256=sha256(ROOT / 'reports/lightgbm_partner_d11/results.json'),
        control_protocol_sha256=sha256(ROOT / 'reports/lightgbm_partner_d11/protocol.json'),
        runtime=baseline['protocol']['runtime'])
    (REPORT / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    result = dict(protocol=protocol, parts={})
    packet = None
    for tag in ('full', 'fold4'):
        t, q = get_rows(tag)
        t = t[np.argsort(ids[t], kind='stable')]
        assert not np.intersect1d(groups[t], groups[q]).size
        old_info = baseline['parts'][tag]
        assert sha256(CONTROL / f'{tag}.txt') == old_info['model_sha256']
        assert sha256(CONTROL / f'{tag}.npz') == old_info['prediction_sha256']
        with np.load(CONTROL / f'{tag}.npz') as z:
            np.testing.assert_array_equal(z['t'], t)
            np.testing.assert_array_equal(z['q'], q)
            np.testing.assert_array_equal(z['ids'], ids[q])
            np.testing.assert_array_equal(z['training_labels'], y[t])
            old = z['probability']
        control = lgb.Booster(model_file=str(CONTROL / f'{tag}.txt'))
        np.testing.assert_array_equal(control.predict(frame.iloc[q], num_threads=1), old)
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(frame.iloc[t], y[t], categorical_feature=list(vocabulary))
        p = model.predict_proba(frame.iloc[q])[:, 1]
        assert p.shape == (len(q),) and np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()
        assert model.booster_.current_iteration() == PARAMS['n_estimators']
        path = OUT / f'{tag}.txt'
        model.booster_.save_model(str(path))
        restored = lgb.Booster(model_file=str(path))
        back = restored.predict(frame.iloc[q], num_threads=1)
        np.testing.assert_array_equal(p, back)
        data = dict(ids=ids[q], parent=parent[q], old=old, new=p, weight=TRANSFER, recipe='increment')
        revised = replay(data)
        np.savez_compressed(OUT / f'{tag}.npz', t=t, q=q, training_labels=y[t],
                            probability=p, revised=revised, **data)
        info = dict(rows=len(q), train_rows=len(t), trees=model.booster_.current_iteration(),
                    native_probability_range=[float(p.min()), float(p.max())],
                    linear_leaves=leaf_statistics(model.booster_),
                    model_sha256=sha256(path), prediction_sha256=sha256(OUT / f'{tag}.npz'),
                    control_model_sha256=old_info['model_sha256'],
                    control_prediction_sha256=old_info['prediction_sha256'],
                    control_reload_max_error=0., reload_max_error=float(np.max(np.abs(p-back))))
        if tag == 'fold4':
            info['native_vs_same_feature_constant'] = comparison(y[q], old, p)
            info['transferred_vs_best'] = comparison(y[q], parent[q], revised)
        else:
            packet = data
            info['native_changes_vs_best'] = int(((p >= .5) != (parent[q] >= .5)).sum())
            info['transfer_changes_vs_best'] = int(((revised >= .5) != (parent[q] >= .5)).sum())
        result['parts'][tag] = info
        print(tag, info, flush=True)
    result['seconds'] = time.monotonic() - start
    result['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    evidence = dict(method='Native linear-leaf LightGBM on the same 25 partner fields and missing/category handling; fixed half logit increment versus the matched cached constant-leaf model.',
                    study='reports/linear_leaf_partner_d11/results.json',
                    protocol_sha256=sha256(REPORT / 'protocol.json'),
                    full=result['parts']['full'], held_fold4=result['parts']['fold4'], exploratory=True)
    result['proposal'] = freeze('linear_leaf_partner', packet, evidence)
    (REPORT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print('COMPLETE', result['proposal'], result['seconds'], result['peak_rss_mib'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
