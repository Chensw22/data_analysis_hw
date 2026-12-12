"""Complete sign-pair symmetry across semantic feature blocks, retaining supports."""
from dataclasses import replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import argparse
import gc
import json
import resource
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT/'artifacts/causilo_d02/packages'))
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.lightpfn_d02.run import load_manifest
from experiments.antithetic_feature_signs_d11.run import sources, WEIGHT
from experiments.antithetic_feature_signs_d11.export import compare
from online_iteration_d12 import freeze, odds, replay
from kaggle_workflow import sha256

OUT = ROOT/'artifacts/native_symmetry_d12'
REPORT = ROOT/'reports/native_symmetry_d12'
BLOCKS = {
    'bills': ['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck', 'TotalPaid'],
    'categories': ['HomePlanet', 'CryoSleep', 'Destination', 'VIP', 'Deck', 'Side'],
    'location': ['Deck', 'CabinNumber', 'Side'],
}


def worker(block, tag, c, complement):
    import torch
    from causilo import CausiloClassifier
    from causilo.v1_5.data.encoding import FeatureEncoder
    from causilo.v1_5.data.columns import CanonicalColumns
    from causilo.v1_5.data.ensemble import make_ensemble_plan
    from causilo.v1_5.execution.outputs import classification_probabilities
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    dest = OUT/block
    dest.mkdir(parents=True, exist_ok=True)
    path = dest/f'{tag}_{c}_{complement}.npz'
    if path.exists():
        print('cached', path.name, flush=True)
        return
    x, y, groups, ids = load_manifest()
    s, q, qids, baseline, source = sources(tag, c)
    np.testing.assert_array_equal(ids[q], qids)
    assert len(s) == 2048 and not np.intersect1d(groups[s], groups[q]).size
    if not len(q):
        np.savez_compressed(path, q=q, ids=ids[q], support=s, member_odds=np.empty((8,0)), seconds=0.)
        return
    encoder, encoded = FeatureEncoder.fit(x.iloc[s])
    columns = CanonicalColumns.fit(encoded, effective_rows=len(s))
    categorical = [x.columns[i] for i in encoder.categorical_columns]
    counts = [] if encoder.categorical is None else [categorical[i] for i in encoder.categorical.log_counts]
    encoded_names = categorical + counts + [x.columns[i] for i in encoder.numerical_columns]
    assert len(encoded_names) == encoded.shape[1]
    desired = np.array([-1. if encoded_names[i] in BLOCKS[block] else 1. for i in columns.order])
    mask = np.ones(columns.n_groups, dtype=np.float32)
    for group in range(columns.n_groups):
        values = desired[columns.groups == group]
        assert len(np.unique(values)) == 1
        mask[group] = values[0]
    if complement:
        mask *= -1
    start = perf_counter()
    plans = []
    def factory(**kwargs):
        plan = make_ensemble_plan(**kwargs)
        plans.append(plan)
        assert plan.feature_signs.shape[1] == len(mask)
        return replace(plan, feature_signs=plan.feature_signs*mask[None,:])
    model = CausiloClassifier(checkpoint_path=WEIGHT, device='cpu', n_estimators=8,
                             random_state=441, max_context=2048, use_kv_cache=True)
    with patch('causilo.v1_5.data.ensemble.make_ensemble_plan', factory):
        model.fit(x.iloc[s], y[s])
    state = model._engine.state.dataset
    np.testing.assert_array_equal(state.columns.order, columns.order)
    np.testing.assert_array_equal(state.ensemble.feature_signs, plans[0].feature_signs[:,columns.groups]*mask[columns.groups])
    np.testing.assert_array_equal(state.ensemble.class_permutations, plans[0].class_permutations)
    assert state.ensemble.feature_views == (0,0,0,0,1,1,2,2)
    members = []
    def capture(outputs, orders):
        members.append(np.stack([a[:,o[1]]-a[:,o[0]] for a,o in zip(outputs,orders,strict=True)]))
        return classification_probabilities(outputs,orders)
    with patch('causilo.v1_5.execution.prediction.classification_probabilities', capture):
        p = np.concatenate([model.predict_proba(x.iloc[q[k:k+64]])[:,1] for k in range(0,len(q),64)])
    logits = np.concatenate(members, axis=1)
    np.testing.assert_allclose(expit(logits.mean(0)), p, atol=5e-6, rtol=0)
    chosen = np.linspace(0,len(q)-1,min(9,len(q)),dtype=int)[::-1]
    back = model.predict_proba(x.iloc[q[chosen]])[:,1]
    np.testing.assert_allclose(back,p[chosen],atol=5e-6,rtol=0)
    np.savez_compressed(path,q=q,ids=ids[q],support=s,labels=y[s],old=baseline,p=p,
                        member_odds=logits,signs=state.ensemble.feature_signs,
                        columns=columns.order,classes=state.ensemble.class_permutations,
                        views=state.ensemble.feature_views,block_mask=mask,
                        seconds=perf_counter()-start,source_sha256=source,
                        weight_sha256=sha256(WEIGHT),repeat_max=float(abs(back-p[chosen]).max()),
                        max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20)
    print(block,tag,c,complement,len(q),round(perf_counter()-start,1),flush=True)
    del model
    gc.collect()


def export(block):
    evidence = dict(method=f'Complete the original global sign pair with a reflection of the {block} block and its global complement. Equal four-arm native logit mean; retain original supports, class encodings, preprocessing and the exact four-terminal production formula.',
                    block_fields=BLOCKS[block],source_protocol='reports/native_symmetry_d12/protocol.json',
                    reference='59682644',exploratory=True,source_hashes={})
    _, y, _, _ = load_manifest()
    for tag in ['full','fold4']:
        with np.load(ROOT/f'artifacts/antithetic_feature_signs_d11/{tag}.npz') as z:
            data={k:z[k] for k in ['ids','parent','old','members','recipe','weight']}
            q=z['q']; paired=z['new']; current=z['p']
        arms=[]
        for complement in (0,1):
            logs=np.full((8,len(q)),np.nan)
            for c in range(6):
                path=OUT/block/f'{tag}_{c}_{complement}.npz'
                with np.load(path) as z:
                    pos=np.searchsorted(q,z['q'])
                    np.testing.assert_array_equal(q[pos],z['q'])
                    np.testing.assert_array_equal(data['ids'][pos],z['ids'])
                    assert np.isnan(logs[:,pos]).all()
                    logs[:,pos]=z['member_odds']
                evidence['source_hashes'][str(path.relative_to(ROOT))]=sha256(path)
            assert np.isfinite(logs).all()
            arms.append(logs.mean(0))
        data['new']=expit((2*odds(paired)+arms[0]+arms[1])/4)
        prediction=replay(data)
        np.savez_compressed(OUT/block/f'{tag}.npz',q=q,p=prediction,current=current,**data)
        if tag=='full':
            full=data
            evidence['changed_best']=int(np.sum((prediction>=.5)!=(current>=.5)))
        else:
            evidence['held_fold4']=compare(y[q],current,prediction)
    name=freeze(f'{block}_sign_orbit',full,evidence)
    evidence['proposal']=name
    (REPORT/f'{block}.json').write_text(json.dumps(evidence,indent=2)+'\n')
    print(json.dumps({k:v for k,v in evidence.items() if k!='source_hashes'},indent=2),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['worker','export'])
    parser.add_argument('block',choices=list(BLOCKS))
    parser.add_argument('--tag',default='full')
    parser.add_argument('--region',type=int,default=0)
    parser.add_argument('--complement',type=int,default=0)
    args=parser.parse_args()
    if args.action=='export':
        export(args.block)
    else:
        with threadpool_limits(2),patch('causilo.v1_5.execution.direct._ENSEMBLE_BATCH_SIZE',2):
            worker(args.block,args.tag,args.region,args.complement)
