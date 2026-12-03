"""Weight two native TabICL support geometries by their training-booking predictive likelihood."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member, load_representation, verified_packet

VERSION = "rank_first_tabicl_mixed_geometries"
WEIGHT_PRIOR = 1.


def inputs(ids, n, known, folds):
    ordinary, raw, learned = (np.full(len(ids), np.nan) for _ in range(3))
    for k in (0,1,2,3,4,"full"):
        tag = k if k=="full" else f"fold{k}"
        rows = np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (folds==k))
        with np.load(ART/"tabicl_four_view_d03"/f"{tag}_ordinary.npz") as z:
            np.testing.assert_array_equal(z["query"],rows)
            ordinary[rows] = z["p"]
        for feature_space, output in (("tabicl_four_view_d03",raw),("tabicl_row_representation_d03",learned)):
            for c in range(6):
                with np.load(ART/feature_space/f"{tag}_cluster{c}.npz") as z:
                    q = z["query"]
                    assert np.isin(q,rows).all() and np.isnan(output[q]).all()
                    output[q] = z["p"]
            assert np.isfinite(output[rows]).all()
    return ordinary, raw, learned


def weight(y, raw, learned):
    # Uniform pseudo-evidence for each geometry keeps the weight away from zero and one.
    def loss(w):
        p = np.clip((1.-w)*raw + w*learned, 1e-9, 1.-1e-9)
        return -np.where(y, np.log(p), np.log1p(-p)).sum() - WEIGHT_PRIOR*(np.log(w)+np.log1p(-w))
    solution = minimize_scalar(loss, method="bounded", bounds=(0.,1.), options={"xatol":1e-10})
    if not solution.success:
        raise RuntimeError(solution.message)
    return float(solution.x)


def main():
    ids, y, parent, known, later = load_four_member()
    n = len(y)
    _, _, row_scored, _, _ = load_representation()
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold, groups = z["folds"][0,:n], z["group"]
    ordinary, raw, learned = inputs(ids,n,known,fold)
    original = replay(parent,ordinary,raw,.5,1e-7)
    np.testing.assert_array_equal(row_scored, replay(parent,ordinary,learned,.5,1e-7))
    raw_packet, official = verified_packet("proposal_rank_first_four_view_tabicl","prediction_packet.npz","59295372","0.83376")
    np.testing.assert_array_equal(official.PassengerId,ids[n:])
    np.testing.assert_array_equal(official.Transported,original[n:]>=.5)
    with np.load(raw_packet) as z:
        np.testing.assert_array_equal(z["local"],raw[n:])
        np.testing.assert_array_equal(z["ordinary"],ordinary[n:])
    weights, learned_mix = {}, np.full(len(ids),np.nan)
    for k in range(5):
        train = np.flatnonzero(known & ~later & (fold!=k))
        query = np.flatnonzero(known & (fold==k))
        if k==4:
            np.testing.assert_array_equal(query,np.flatnonzero(later))
            query = np.r_[query,np.arange(n,len(ids))]
        assert not np.intersect1d(groups[train],groups[query]).size
        w = weight(y[train],raw[train],learned[train])
        weights[k] = w
        learned_mix[query] = (1-w)*raw[query]+w*learned[query]
    combined = replay(parent,ordinary,learned_mix,.5,1e-7)
    fixed = replay(parent,ordinary,(raw+learned)/2,.5,1e-7)
    masks = dict(all=known,later=later,**{f"fold{k}":known & (fold==k) for k in range(5)})
    statistics = {key:{s:comparison(y[m],baseline[:n][m],combined[:n][m]) for s,m in masks.items()}
                  for key,baseline in (("raw_59295372",original),("learned_59298023",row_scored),("uniform",fixed),("parent_59260190",parent))}
    changes = {key:int(((p[n:]>=.5)!=(combined[n:]>=.5)).sum()) for key,p in
               (("raw_59295372",original),("learned_59298023",row_scored),("uniform",fixed),("parent_59260190",parent))}
    report = dict(version=VERSION,weights=weights,results=statistics,changed=changes,
                  method="Cross-fit one native probability-mixture weight using earlier out-of-booking labels, optimizing log loss with a Beta(2,2) prior. Apply the fixed half-log-odds regional correction to the scored Causilo parent.")
    (ROOT/"reports/tabicl_row_representation_d03/mixed_geometries.json").write_text(json.dumps(report,indent=2)+"\n")
    print(weights,changes,{k:(s["all"]["net"],s["later"]["net"]) for k,s in statistics.items()})
    if min(statistics[k]["all"]["net"] for k in ("raw_59295372","learned_59298023"))<=0:
        return
    folder, signed = ART/("proposal_"+VERSION), ROOT/"reports"/("proposal_"+VERSION)
    for d in (folder,signed):
        d.mkdir(exist_ok=True)
    packet = folder/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[n:],parent=parent[n:],ordinary=ordinary[n:],raw=raw[n:],learned=learned[n:],w=weights[4])
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids[n:])
        w = z["w"].item()
        restored = replay(z["parent"],z["ordinary"],(1-w)*z["raw"]+w*z["learned"],.5,1e-7)
    np.testing.assert_array_equal(restored,combined[n:])
    csv = folder/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=restored>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=combined[n:],reload_probability=restored)).to_csv(folder/"test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=n,model_sha256=sha256(packet),
                    changed=changes["parent_59260190"],reload_difference=0)
    assert manifest["valid"]
    for d in (folder,signed):
        for name,value in (("selection",report),("manifest",manifest)):
            (d/f"{name}.json").write_text(json.dumps(value,indent=2)+"\n")


if __name__=="__main__":
    main()
