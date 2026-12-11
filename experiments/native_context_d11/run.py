"""Keep the eight regional Causilo sign/label views, using rank-Gaussian inputs in all eight."""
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

OUT = ROOT / 'artifacts/native_context_d11'
REPORT = ROOT / 'reports/native_context_d11'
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
        return replace(plan, feature_views=(2,) * len(plan.feature_views)) if rank else plan
    with patch('causilo.v1_5.data.ensemble.make_ensemble_plan', factory):
        model.fit(x.iloc[s], y[s])
    state = model._engine.state.dataset
    assert len(plans) == 1 and len(state.targets) == 2048
    np.testing.assert_array_equal(state.ensemble.feature_signs, plans[0].feature_signs[:, state.columns.groups])
    np.testing.assert_array_equal(state.ensemble.class_permutations, plans[0].class_permutations)
    assert state.ensemble.feature_views == ((2,) * 8 if rank else (0, 0, 0, 0, 1, 1, 2, 2))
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

def region(tag, c, probe=False):
    x, y, groups, ids = load_manifest()
    s, q, qids, baseline, source = sources(tag, c)
    np.testing.assert_array_equal(ids[q], qids)
    assert len(s) == 2048 and not np.isin(groups[s], groups[q]).any()
    if probe:
        q, baseline = q[:48], baseline[:48]
    filename = OUT / f'{tag}_{c}{"_probe" if probe else ""}.npz'
    if filename.exists():
        print('cached', filename.name, flush=True)
        return
    if not len(q):
        np.savez_compressed(filename, q=q, ids=ids[q], support=s, old=baseline, p=baseline,
                            source=source, seconds=0., max_rss_mib=0.)
        return
    if probe:
        ordinary, checks = infer(x, y, s, q, False)
        np.testing.assert_allclose(ordinary, baseline, atol=5e-6, rtol=0)
    p, meta = infer(x, y, s, q, True)
    if probe:
        for key in ('signs', 'classes', 'columns'):
            np.testing.assert_array_equal(checks[key], meta[key])
        (REPORT / 'probe.json').write_text(json.dumps(dict(
            region=c, rows=len(q), baseline_max_error=float(np.max(abs(ordinary-baseline))),
            same_signs_classes_and_columns=True, ordinary_seconds=checks['seconds'], rank_seconds=meta['seconds'],
            max_rss_mib=meta['max_rss_mib'], raw_changes=int(np.sum((p>=.5)!=(baseline>=.5))),
            repeat_max=meta['repeat_max']), indent=2)+'\n')
    np.savez_compressed(filename, q=q, ids=ids[q], support=s, labels=y[s], old=baseline, p=p,
                        source=source, weight_sha256=sha256(WEIGHT), **meta)
    print(tag, c, len(q), round(meta['seconds'],1), round(meta['max_rss_mib']), flush=True)

def assess(tags):
    from scored_partner_incumbent import load
    from experiments.causilo_full_control_d03.run import comparison
    from experiments.booking_graph_variation_d05.export_tied_mean import load_members
    ids, y, parent, known, late = load()
    mids, my, members, _, _ = load_members()
    np.testing.assert_array_equal(mids,ids)
    np.testing.assert_array_equal(my,y)
    odds=lambda p:logit(p.clip(1e-7,1-1e-7))
    def move(q,b,a):
        increment=.5*(odds(a)-odds(b))
        changed=expit(odds(members[:,q])+increment).mean(axis=0)
        partner_delta=odds(parent[q])-odds(members[:,q].mean(axis=0))
        return expit(odds(changed)+partner_delta)
    rows=[]; before=[]; after=[]; source=[]
    report={}
    for tag in tags:
        parts=[]
        for c in range(6):
            path=OUT/f'{tag}_{c}.npz'
            if not path.exists():
                continue
            with np.load(path) as z:
                np.testing.assert_array_equal(z['ids'],ids[z['q']])
                parts.append((z['q'],z['old'],z['p']))
                source.append(str(path.relative_to(ROOT)))
        if not parts:
            continue
        q=np.concatenate([p[0] for p in parts]); b=np.concatenate([p[1] for p in parts]); a=np.concatenate([p[2] for p in parts])
        ix=np.argsort(q);q,b,a=q[ix],b[ix],a[ix]
        moved=move(q,b,a)
        rows.append(q);before.append(b);after.append(a)
        if tag!='full':
            report[tag]=dict(native=comparison(y[q],b,a),transfer=comparison(y[q],parent[q],moved),complete_regions=len(parts)==6)
        else:
            report[tag]=dict(rows=len(q),changed=int(np.sum((moved>=.5)!=(parent[q]>=.5))),complete_regions=len(parts)==6)
        np.savez_compressed(OUT/f'{tag}.npz',q=q,ids=ids[q],old=b,p=a,parent=parent[q],moved=moved, production_members=members[:,q], partner_delta=odds(parent[q])-odds(members[:,q].mean(axis=0)), native_delta=.5*(odds(a)-odds(b)))
    if rows:
        q,b,a=np.concatenate(rows),np.concatenate(before),np.concatenate(after)
        labelled=q<len(y);q,b,a=q[labelled],b[labelled],a[labelled]
        moved=move(q,b,a)
        if len(q):
            report['pooled']=dict(native=comparison(y[q],b,a),transfer=comparison(y[q],parent[q],moved))
    report['method']='Same regional support, same eight feature-sign vectors, same class permutations and canonical column order. All eight native feature views changed to rank-Gaussian; add half the native log-odds difference to each of four scored member logits, retain their arithmetic probability mean, then retain the final partner increment.'
    report['files']=source
    (REPORT/('full_results.json' if 'full' in tags else 'results.json')).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    if sys.argv[1]=='assess':
        with threadpool_limits(2):assess(sys.argv[2:])
    else:
        import torch
        torch.set_num_threads(2);torch.set_num_interop_threads(1)
        with threadpool_limits(2), patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',2):
            region(sys.argv[1],int(sys.argv[2]),len(sys.argv)>3 and sys.argv[3]=='probe')
