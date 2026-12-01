"""Select solo TabICL demonstrations by label-blind estimates of outcome uncertainty."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'artifacts/dec01_select_demonstrations_by_outcome_uncertainty'
REPORT = ROOT / 'reports/nov23_matched_learning_curve/select_demonstrations_by_outcome_uncertainty_d01.json'
TAGS = ('risk-72157','risk-95239','contiguous')


def evaluate_contexts():
    import torch
    from tabicl_routed_context_n23 import DIGEST, WEIGHT, TabICLClassifier
    assert hashlib.sha256(WEIGHT.read_bytes()).hexdigest() == DIGEST
    torch.set_num_threads(2)
    raw = pd.read_pickle(OUT/'raw.pkl')
    for path in sorted(OUT.glob('design_*.npz')):
        with np.load(path) as z:
            labels = z['labels']
            supports = z['supports']
            q = z['q']
        result_path = OUT/path.name.replace('design_', 'scores_')
        if result_path.exists():
            with np.load(result_path) as z:
                np.testing.assert_array_equal(q,z['q'])
                np.testing.assert_array_equal(supports,z['supports'])
                np.testing.assert_array_equal(labels,z['labels'])
            continue
        values = []
        for support, truth in zip(supports,labels,strict=True):
            model = TabICLClassifier(n_estimators=1, model_path=WEIGHT, allow_auto_download=False, device='cpu',
                    batch_size=1, n_jobs=2, random_state=10283, kv_cache=False, use_amp=False, use_fa3=False)
            model.fit(raw.iloc[support],truth)
            values.append(model.predict_proba(raw.iloc[q])[:,1])
        np.savez_compressed(result_path,q=q,supports=supports,labels=labels,p=np.stack(values,axis=1))


def run():
    from age_hazard_evidence_n29 import count
    from blind_neural_kernel_benchmark_d01 import allocation
    from conditional_spending_tabicl_n28 import raw13
    from inventory_support_model_disagreements_d01 import OUT as OLD
    from nested_consensus_error_students_n30 import boost
    from paired_view_interactions_n28 import matrices
    from six_scored_releases_d01 import load
    ids,y,inc,known,later,six,_ = load()
    n = len(y)
    df = pd.concat([pd.read_csv(ROOT/'data/raw'/f) for f in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(df.PassengerId,ids)
    group = df.PassengerId.str[:4].astype(int).to_numpy()
    solo = ~pd.Series(group).duplicated(keep=False).to_numpy()
    late_orders = np.unique(group[:n][later])
    x = np.column_stack(matrices(df))
    trainable = ~np.isin(group[:n],late_orders)
    OUT.mkdir(exist_ok=True)
    raw13(df.drop(columns=['Name','Transported'])).to_pickle(OUT/'raw.pkl')
    plans = {}
    for tag in TAGS:
        fold = (group*3//(group.max()+1)) if tag=='contiguous' else allocation(group,tag,3)
        inner = allocation(group,tag+'source',3)
        for k in range(3):
            t = np.flatnonzero((fold[:n]!=k) & trainable)
            q = np.flatnonzero((fold==k) & solo)
            assert not np.isin(group[t],group[q]).any()
            # Both donor and query risk come from a model trained on two thirds
            # of the outer learning pool, disjoint from all query orders.
            source = t[solo[t]]
            p_src = np.full(len(ids),np.nan)
            p_query = []
            for j in range(3):
                train = t[inner[t]!=j]
                donor = source[inner[source]==j]
                model = boost().fit(x[train],y[train])
                p_src[donor] = model.predict_proba(x[donor])[:,1]
                p_query.append(model.predict_proba(x[q])[:,1])
            # Use a single deterministically assigned inner model per query so the
            # variance of the query scores matches that of the donor scores.
            estimate = np.column_stack(p_query)[np.arange(len(q)),inner[q]]
            ambiguity = abs(estimate-.5)
            donor_margin = abs(p_src[source]-.5)
            edge = np.quantile(donor_margin,.25)
            high = q[ambiguity<=edge]
            rng = np.random.default_rng(55413+k)
            shuffled = rng.permutation(len(source))
            size = min(640,len(source))
            random = source[shuffled[:size]]
            close = source[shuffled[np.argsort(donor_margin[shuffled],kind='stable')[:size]]]
            mix = np.r_[close[:size//2], random[~np.isin(random,close[:size//2])][:size-size//2]]
            supports = np.stack([random,close,mix])
            assert len(high)>0 and all(len(np.unique(s))==size for s in supports)
            path = OUT/f'design_{tag}_{k}.npz'
            np.savez_compressed(path,q=high,supports=supports,labels=y[supports])
            plans[tag,k] = high
    subprocess.run([str(ROOT/'.venv-tabpfn/bin/python'),__file__,'predict'],check=True)
    with np.load(OLD/'aligned.npz') as d:
        np.testing.assert_array_equal(ids,d['ids'])
        quiet = six & ~d['votes'].any(1)
    wrong = y!=inc[:n]
    def stats(flag):
        return {s:count(flag[:n],m,wrong) for s,m in dict(all=known, shared=known&six[:n],
                    previously_unreached=known&quiet[:n], later=known&later).items()} | {'test':int(flag[n:].sum())}
    results, masks = {}, []
    for tag in TAGS:
        p = np.full((len(ids),3),np.nan)
        for k in range(3):
            with np.load(OUT/f'scores_{tag}_{k}.npz') as z:
                np.testing.assert_array_equal(plans[tag,k],z['q'])
                p[z['q']] = z['p']
        active = np.isfinite(p[:,0])
        random, focused, mixture = (p>=.5).T
        unique = active & (inc!=focused) & (random==inc)
        rules = dict(focused=active & (inc!=focused), changed_by_demonstrations=unique,
                     confirmed=unique & (mixture!=inc))
        masks.append(rules)
        labeled = active[:n] & known
        results[tag] = dict(population=stats(active),correct=((p[:n][labeled]>=.5)==y[labeled,None]).sum(0).tolist(),
                            rules={key:stats(mask) for key,mask in rules.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,p=p,**rules)
    results['repeated'] = {key:stats(np.stack([r[key] for r in masks]).sum(0)>=2) for key in masks[0]}
    REPORT.write_text(json.dumps(dict(reference=59194640,results=results, method=
        'On solo passengers in the most ambiguous quarter of the early donor distribution, compare the same '
        'frozen TabICLv2, seed and example budget using random solo orders, the 640 most uncertain solo orders, '
        'or half of each. All support labels come from other early orders. Individual scores for ranking '
        'the donors also exclude their own orders. All later bookings are excluded throughout from training.'
    ),indent=2)+'\n')
    print(results,flush=True)


if __name__ == '__main__':
    if sys.argv[1:]==['predict']:
        evaluate_contexts()
    else:
        run()
