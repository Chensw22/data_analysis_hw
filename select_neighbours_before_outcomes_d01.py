"""First identify similar bookings without outcomes, then fit their conditional outcome order."""
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.neighbors import NearestNeighbors
from threadpoolctl import threadpool_limits

from age_hazard_evidence_n29 import ART, FEES, ROOT, count
from five_scored_releases_d01 import load
from overlap_manifest_error_repairs_d01 import OUT as HISTORY
from paired_view_interactions_n28 import matrices
from rank_local_opposite_passengers_d01 import OUT as BEFORE, fit, permute_pairs

REPORT = ROOT/'reports/nov23_matched_learning_curve/select_neighbours_before_outcomes_d01.json'
OUT = ART/'dec01_select_neighbours_before_outcomes'


def build_graph(metric, booking):
    candidates = NearestNeighbors(n_neighbors=64,algorithm='kd_tree').fit(metric)
    found = candidates.kneighbors(metric,return_distance=False)
    left = []
    right = []
    for i,others in enumerate(found):
        others = others[booking[others]!=booking[i]]
        _,idx = np.unique(booking[others],return_index=True)
        others = others[np.sort(idx)[:16]]
        left.extend([i]*len(others))
        right.extend(others)
    return np.array(left),np.array(right)


def compare_edges(left, right, truth):
    discord = truth[left]!=truth[right]
    a,b = left[discord],right[discord]
    return np.where(truth[a],a,b),np.where(truth[b],a,b)


def run():
    ids,y,parent,known,later,_,_ = load()
    f = pd.concat([pd.read_csv(ROOT/'data/raw'/file) for file in ('train.csv','test.csv')],ignore_index=True)
    np.testing.assert_array_equal(f.PassengerId.to_numpy(str),ids)
    with np.load(HISTORY/'aligned.npz') as h:
        np.testing.assert_array_equal(h['ids'],ids)
        uncorrected = h['uncovered']
    views = matrices(f)
    x = np.column_stack(views)
    group = f.PassengerId.str[:4].to_numpy()
    charges = f[FEES].gt(0).to_numpy()
    n = len(y)
    areas = dict(all=np.ones(len(ids),bool), uncorrected=uncorrected,
                 zero=uncorrected&~charges.any(1)&parent,
                 mixed=uncorrected&charges[:,[0,3,4]].any(1)&charges[:,[1,2]].any(1)&~parent)
    def stats(rule):
        return {tag:dict(**count(rule[:n],known&m[:n],y!=parent[:n]),later=count(rule[:n],later&m[:n],y!=parent[:n]),
                         test=int((rule[n:]&m[n:]).sum())) for tag,m in areas.items()}
    partitions = {}
    policies = []
    OUT.mkdir(exist_ok=True)
    for step,tag in enumerate(('d01-near-15233','d01-near-88721','contiguous')):
        with np.load(BEFORE/f'{tag}.npz') as h:
            np.testing.assert_array_equal(ids,h['ids'])
            fold = h['fold']
            baseline = h['scores'][:,0]
        scores = np.full((len(ids),3),np.nan)
        diagnostics = []
        for k in range(5):
            t = np.flatnonzero(fold[:n]!=k)
            q = np.flatnonzero(fold==k)
            assert not np.isin(group[t],group[q]).any()
            metric = np.column_stack([((v[t]-v[t].mean(0))/np.maximum(.15,v[t].std(0))).clip(-4,4)
                                     /np.sqrt(v.shape[1]) for v in views])
            left,right = build_graph(metric,group[t])
            fake = permute_pairs(left,right,group[t],54991+5*step+k)
            actual_edges = compare_edges(left,right,y[t])
            random_edges = compare_edges(left,fake,y[t])
            bank = lgb.Dataset(x[t],y[t].astype(float),free_raw_data=False,params=dict(feature_pre_filter=False))
            for j,(pairs,total) in enumerate(((actual_edges,len(left)),(random_edges,len(left)),
                                              (actual_edges,len(actual_edges[0])))):
                scores[q,j] = fit(bank,x[q],*pairs,comparisons=total)
            diagnostics.append(dict(pairs=len(left),near_discord=len(actual_edges[0]),shuffled_discord=len(random_edges[0])))
        assert np.isfinite(scores).all()
        decisions = scores>=0
        small,sham,full = (decisions!=parent[:,None]).T
        same_base = (baseline>=0)==parent
        plans = dict(near_all=small,near_cross=small & same_base,near_specific=small & ~sham & same_base,
                     both_weights=small & full & same_base, both_weights_specific=small & full & ~sham & same_base)
        policies.append(plans)
        partitions[tag] = dict(correct=(decisions[:n]==y[:,None]).sum(0).tolist(),
                brier=np.square(expit(scores[:n])-y[:,None]).mean(0).tolist(),comparisons=diagnostics,
                proposals={key:stats(rule) for key,rule in plans.items()})
        np.savez_compressed(OUT/f'{tag}.npz',ids=ids,y=y,fold=fold,scores=scores)
        print(tag,partitions[tag]['correct'],flush=True)
    repeated = {k:stats(np.stack([p[k] for p in policies]).sum(0)>=2) for k in policies[0]}
    REPORT.write_text(json.dumps(dict(partitions=partitions,replicated=repeated,
          columns=['label_blind_local','rewired_before_comparison','local_reweighted_to_discordant'],
          method='For every training row choose up to sixteen nearest other bookings before using any '
          'outcomes. Compare local edges with degree-preserving random edges assembled before observing labels. '
          'Opposite-outcome pairs contribute to conditional ranking, while the primary normalizer counts '
          'every preselected edge. The third fit normalizes over discordant edges only.'),indent=2)+'\n')
    print(repeated,flush=True)


if __name__=='__main__':
    with threadpool_limits(1):
        run()
