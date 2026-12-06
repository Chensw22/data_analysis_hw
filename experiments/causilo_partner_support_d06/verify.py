"""Verify frozen support membership and recompute held scores from saved predictions."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.causilo_partner_support_d06.geometry import OUT, REPORT, PROTOCOL, descriptors
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256
from scored_partner_incumbent import load


def geometry(tag, x, ids, groups, links):
    t, q = get_rows(tag)
    distance, route = distances(x, t, q)
    file = OUT / f'{tag}_plan.npz'
    direct_counts = []
    with np.load(file) as z:
        for key, wanted in [('q', q), ('train', t), ('ids', ids[q]), ('routing', route),
                            ('matched', links[0,q] >= 0), ('protocol', sha256(PROTOCOL))]:
            np.testing.assert_array_equal(z[key], wanted)
        for c, supports in enumerate(z['support']):
            pool = t[np.argsort(distance[:, c], kind='stable')[:4096]]
            base_mask, real, sham = np.isin(pool, supports[0]), np.isin(pool, supports[1]), np.isin(pool, supports[2])
            np.testing.assert_array_equal(base_mask, np.arange(4096) < 2048)
            direct = np.isin(groups[pool], links[:, q[route == c]])
            missing = links[0, pool] < 0
            ends = (0, 1024, 1536, 2048, 2560, 3072, 3584, 4096)
            swaps = int((links[0, q[route == c]] >= 0).any())
            target = [1024, 512-192*swaps, 512-192*swaps, 192*swaps, 96*swaps, 64*swaps, 32*swaps]
            for support, changed in zip(supports[1:], (real, sham), strict=True):
                assert len(np.unique(support)) == 2048 and np.isin(support, t).all()
                np.testing.assert_array_equal(changed[direct|missing], base_mask[direct|missing])
                assert [int(changed[a:b].sum()) for a, b in zip(ends, ends[1:])] == target
            direct_counts.append(int((direct & base_mask).sum()))
    return dict(matched=int((links[0,q] >= 0).sum()), rows=len(q),
                unchanged_direct_support_rows_by_region=direct_counts, plan_sha256=sha256(file))


def replay(kind, tags, ids, y, parent, groups):
    vec = {name: [] for name in ['y','parent','ordinary','real','sham','real_transfer','sham_transfer']}
    for tag in tags:
        t, q = get_rows(tag)
        file = OUT / f'{kind}_{tag}.npz'
        plan = OUT / f'{tag}_plan.npz'
        with np.load(file) as z, np.load(plan) as bank:
            for key, want in [('ids',ids[q]), ('q',q), ('t',t), ('labels',y[t]), ('plan',sha256(plan))]:
                np.testing.assert_array_equal(z[key], want)
            assert not np.isin(groups[q], groups[t]).any()
            p = z['p'].astype(np.float64)
            assert p.shape == (3,len(q)) and np.isfinite(p).all()
            for i in (1,2):
                np.testing.assert_array_equal(p[i,~bank['matched']], p[0,~bank['matched']])
            for source in json.loads(z['sources'].item()):
                assert sha256(ROOT / source['source']) == source['digest']
        v = parent[q]
        for name, value in zip(vec, (y[q], v, *p, *(expit(logit(v.clip(1e-7, 1-1e-7)) +
                .25*(logit(mod.clip(1e-7, 1-1e-7))-logit(p[0].clip(1e-7, 1-1e-7)))) for mod in p[1:])), strict=True):
            vec[name].append(value)
    vec = {k:np.concatenate(v) for k,v in vec.items()}
    count = {k:int(((v>=.5)==vec['y']).sum()) for k,v in vec.items() if k!='y'}
    return dict(tags=tags, rows=len(vec['y']), correct=count)


def main():
    x, y, groups, ids = load_manifest()
    rid, gr, links, _ = descriptors()
    np.testing.assert_array_equal(rid,ids); np.testing.assert_array_equal(gr,groups)
    result = {'protocol_sha256':sha256(PROTOCOL),'geometry':{},'replayed':{}}
    for file in sorted(OUT.glob('*_plan.npz')):
        tag = file.name.split('_')[0]
        result['geometry'][tag] = geometry(tag,x,ids,groups,links)
    for prefix in ['fold','alt']:
        roster, labels, parent, _, _ = load(alternate=prefix=='alt')
        np.testing.assert_array_equal(roster,ids); np.testing.assert_array_equal(labels,y)
        for kind in ['native','proxy']:
            tags = [f'{prefix}{i}' for i in range(5) if (OUT/f'{kind}_{prefix}{i}.npz').exists()]
            if not tags:
                continue
            result['replayed'][f'{kind}_{prefix}'] = replay(kind,tags,ids,y,parent,groups)
    (REPORT/'replay.json').write_text(json.dumps(result,indent=2)+'\n')
    for k,v in result['replayed'].items():
        print(k,v,flush=True)


if __name__ == '__main__':
    with threadpool_limits(1):
        main()
