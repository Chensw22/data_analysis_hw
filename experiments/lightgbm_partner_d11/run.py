"""One fixed native LightGBM fit on the production 25-field partner table."""
from pathlib import Path
import json
import os
import resource
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import lightgbm as lgb
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.lq_partner_loss_d11.run import build_features
from experiments.catboost_single_missing_d03.run import CATEGORIES
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from scored_partner_incumbent import load
from scored_context_incumbent import verified_packet
from kaggle_workflow import sha256
from online_iteration_d11 import freeze, replay

OUT = ROOT / 'artifacts/lightgbm_partner_d11'
REPORT = ROOT / 'reports/lightgbm_partner_d11'
TRANSFER = .5
PARAMS = dict(n_estimators=500, learning_rate=.03, num_leaves=15, max_depth=6,
              min_child_samples=30, reg_lambda=5, random_state=441, n_jobs=1,
              objective='binary', verbosity=-1, deterministic=True, force_col_wise=True)


def frame_for_lightgbm():
    frame, y, groups, ids = build_features()
    vocabulary = {}
    missing_before = {}
    for name in frame:
        if name in CATEGORIES:
            values = frame[name].mask(frame[name].eq('?'))
            vocabulary[name] = sorted(values.dropna().unique().tolist())
            missing_before[name] = int(values.isna().sum())
            frame[name] = pd.Categorical(values, categories=vocabulary[name])
        else:
            missing_before[name] = int(frame[name].isna().sum())
    assert frame.shape == (12970, 25)
    assert frame.isna().sum().to_dict() == missing_before
    return frame, y, groups, ids, vocabulary, missing_before


def main():
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, parent, _, _ = load()
    frame, truth, groups, order, vocabulary, missing = frame_for_lightgbm()
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(truth, y)
    cats = list(vocabulary)
    source, _ = verified_packet('proposal_rank_first_cross_booking_partner_features',
                               'prediction_packet.npz', '59446939', '0.83633')
    runtime = ROOT / '.venv/lib/python3.12/site-packages/sklearn/.dylibs/libomp.dylib'
    protocol = dict(
        reference='59446939',
        hypothesis='Fit a native leaf-wise LightGBM on the same production partner fields, changing the supervised fitting structure rather than reweighting archived base forecasts.',
        novelty='No exact input/recipe cached in experiments. Existing lagaboost_partner_d07 jointly fitted GPBoost random effects with 160 rounds, learning rate .055 and another seed; cross_booking_count_boost_d06 used only 15 fields and another objective/training partition.',
        settings=PARAMS, lightgbm_version=lgb.__version__, fields=list(frame),
        categorical=cats, category_vocabulary=vocabulary,
        missing='Restore categorical ? sentinels to native missing values; preserve numeric NaN. Shared category vocabulary uses the visible unlabeled manifest and no outcome labels.',
        missing_counts=missing,
        release='Full fit first, only existing fold4 diagnostic. Fixed half log-odds change versus the production same-feature CatBoost model, added to original best. No parameter or weight search.',
        source_sha256=sha256(Path(__file__)),
        feature_source_sha256=sha256(ROOT / 'experiments/lq_partner_loss_d11/run.py'),
        production_packet_sha256=sha256(source),
        pair_links_sha256=sha256(ROOT / 'artifacts/booking_party_matching_d06/pairs.npz'),
        runtime=dict(libomp_path=str(runtime.relative_to(ROOT)), libomp_sha256=sha256(runtime),
                     dyld_library_path=os.environ.get('DYLD_LIBRARY_PATH'),
                     note='Process-local library lookup; no package installation or machine configuration changes.'))
    (REPORT / 'protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    result = dict(protocol=protocol, parts={})
    packet = None
    for tag in ('full', 'fold4'):
        t, q = get_rows(tag)
        t = t[np.argsort(ids[t], kind='stable')]
        assert not np.intersect1d(groups[t], groups[q]).size
        model = lgb.LGBMClassifier(**PARAMS)
        model.fit(frame.iloc[t], y[t], categorical_feature=cats)
        p = model.predict_proba(frame.iloc[q])[:, 1]
        assert p.shape == (len(q),) and np.isfinite(p).all()
        assert ((p >= 0) & (p <= 1)).all()
        assert model.booster_.current_iteration() == PARAMS['n_estimators']
        path = OUT / f'{tag}.txt'
        model.booster_.save_model(str(path))
        restored = lgb.Booster(model_file=str(path))
        back = restored.predict(frame.iloc[q], num_threads=1)
        np.testing.assert_array_equal(p, back)
        if tag == 'full':
            np.testing.assert_array_equal(np.sort(t), np.arange(len(y)))
            np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
            with np.load(source) as z:
                np.testing.assert_array_equal(z['ids'], ids[q])
                old = z['new']
        else:
            with np.load(ROOT / 'artifacts/booking_party_matching_d06/fold4.npz') as z:
                np.testing.assert_array_equal(z['ids'], ids[q])
                np.testing.assert_array_equal(z['labels'], y[z['t']])
                np.testing.assert_array_equal(z['t'], t)
                old = z['real']
        data = dict(ids=ids[q], parent=parent[q], old=old, new=p,
                    weight=TRANSFER, recipe='increment')
        revised = replay(data)
        np.savez_compressed(OUT / f'{tag}.npz', t=t, q=q, training_labels=y[t],
                            probability=p, revised=revised, **data)
        info = dict(rows=len(q), train_rows=len(t), trees=model.booster_.current_iteration(),
                    native_probability_range=[float(p.min()), float(p.max())],
                    model_sha256=sha256(path), prediction_sha256=sha256(OUT / f'{tag}.npz'),
                    reload_max_error=float(np.max(np.abs(p-back))))
        if tag == 'fold4':
            info['native_vs_same_feature_catboost'] = comparison(y[q], old, p)
            info['transferred_vs_best'] = comparison(y[q], parent[q], revised)
        else:
            packet = data
            info['native_changes_vs_best'] = int(((p >= .5) != (parent[q] >= .5)).sum())
            info['transfer_changes_vs_best'] = int(((revised >= .5) != (parent[q] >= .5)).sum())
        result['parts'][tag] = info
        print(tag, info, flush=True)
    result['seconds'] = time.monotonic() - start
    result['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    evidence = dict(method='Native LightGBM with the same 25 partner fields and native missing/category handling; fixed half logit increment versus same-feature CatBoost.',
                    study='reports/lightgbm_partner_d11/results.json',
                    protocol_sha256=sha256(REPORT / 'protocol.json'),
                    full=result['parts']['full'], held_fold4=result['parts']['fold4'], exploratory=True)
    result['proposal'] = freeze('lightgbm_partner', packet, evidence)
    (REPORT / 'results.json').write_text(json.dumps(result, indent=2) + '\n')
    print('COMPLETE', result['proposal'], result['seconds'], result['peak_rss_mib'], flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
