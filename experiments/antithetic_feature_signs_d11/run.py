"""Pair the original eight mixed-view Causilo members with their globally negated feature signs."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import gc
import json
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'artifacts/causilo_d02/packages'))
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from kaggle_workflow import sha256

OUT = ROOT / 'artifacts/antithetic_feature_signs_d11'
REPORT = ROOT / 'reports/antithetic_feature_signs_d11'
WEIGHT = ROOT / 'artifacts/causilo_d02/model.safetensors'

def infer(x, y, s, q, rank):
    from causilo import CausiloClassifier
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    from causilo.v1_5.execution.outputs import classification_probabilities
    start = perf_counter()
    model = CausiloClassifier(checkpoint_path=WEIGHT, device='cpu', n_estimators=8,
                             random_state=441, max_context=2048, use_kv_cache=True)
    plans = []
    def factory(**args):
        plan = make_ensemble_plan(**args)
        plans.append(plan)
        return replace(plan, feature_signs=-plan.feature_signs) if rank else plan
    with patch('causilo.v1_5.data.ensemble.make_ensemble_plan', factory):
        model.fit(x.iloc[s], y[s])
    state = model._engine.state.dataset
    assert len(plans) == 1 and len(state.targets) == 2048
    np.testing.assert_array_equal(state.ensemble.feature_signs, (-1 if rank else 1)*plans[0].feature_signs[:, state.columns.groups])
    np.testing.assert_array_equal(state.ensemble.class_permutations, plans[0].class_permutations)
    assert state.ensemble.feature_views == (0, 0, 0, 0, 1, 1, 2, 2)
    members=[]
    def capture(outputs, orders):
        members.append(np.stack([o[:, order[1]]-o[:, order[0]] for o, order in zip(outputs, orders, strict=True)]))
        return classification_probabilities(outputs, orders)
    with patch('causilo.v1_5.execution.prediction.classification_probabilities', capture):
        p = np.concatenate([model.predict_proba(x.iloc[q[i:i+64]])[:, 1] for i in range(0, len(q), 64)])
    member_odds=np.concatenate(members,axis=1)
    np.testing.assert_allclose(expit(member_odds.mean(axis=0)),p,atol=5e-6,rtol=0)
    keys = dict(signs=state.ensemble.feature_signs, classes=state.ensemble.class_permutations,
                columns=state.columns.order, views=state.ensemble.feature_views, member_odds=member_odds)
    check_q = np.linspace(0, len(q)-1, min(9, len(q)), dtype=int)[::-1]
    check = model.predict_proba(x.iloc[q[check_q]])[:, 1]
    np.testing.assert_allclose(check, p[check_q], atol=5e-6, rtol=0)
    seconds = perf_counter() - start
    del model
    gc.collect()
    return p.astype(float), dict(**keys, seconds=seconds, max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
                                repeat_max=float(np.max(abs(check-p[check_q]))))

def sources(tag, c):
    basename = f'{tag}_cluster{c}.npz'
    old = ROOT / 'artifacts/causilo_four_member_context_d02' / basename
    with np.load(old) as z, np.load(ROOT / 'artifacts/causilo_eight_context_members_d03' / basename) as ref:
        assert ref['source_sha256'].item() == sha256(old)
        np.testing.assert_array_equal(z['query'], ref['q'])
        return z['train'], z['query'], ref['ids'], ref['p'].astype(float), sha256(old)

def region(tag, c):
    x, y, groups, ids = load_manifest()
    s, q, qids, baseline, source = sources(tag, c)
    np.testing.assert_array_equal(ids[q], qids)
    assert len(s) == 2048 and not np.isin(groups[s], groups[q]).any()
    filename = OUT / f'{tag}_{c}.npz'
    if filename.exists():
        print('cached', filename.name, flush=True)
        return
    if not len(q):
        np.savez_compressed(filename, q=q, ids=ids[q], support=s, old=baseline, p=baseline,
                            source=source, seconds=0., max_rss_mib=0.)
        return
    p, meta = infer(x, y, s, q, True)
    with np.load(ROOT/'artifacts/native_context_d11'/f'{tag}_{c}.npz') as original:
        for key in ('classes','columns'):
            np.testing.assert_array_equal(meta[key],original[key])
        np.testing.assert_array_equal(meta['signs'],-original['signs'])
        np.testing.assert_array_equal(original['support'],s)
    np.savez_compressed(filename, q=q, ids=ids[q], support=s, labels=y[s], old=baseline, p=p,
                        source=source, weight_sha256=sha256(WEIGHT), **meta)
    print(tag, c, len(q), round(meta['seconds'],1), round(meta['max_rss_mib']), flush=True)

if __name__=='__main__':
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    with threadpool_limits(2), patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',2):
        region(sys.argv[1],int(sys.argv[2]))
