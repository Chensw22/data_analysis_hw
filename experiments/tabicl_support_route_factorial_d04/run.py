"""Separate changing the context examples from changing the region assigned to a passenger."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_class_name_geometry_d04.compare_scored import CONTROL, region_scores
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_hierarchical_regions_d04.worker import inputs
from experiments.tabicl_nested_reliability_d04.run import native
from scored_context_incumbent import ART, load_label_sensitive, representation_contexts

OUT = ART / "tabicl_support_route_factorial_d04"
REPORT = ROOT / "reports" / OUT.name


def crossed(tag, x, y, ids, q, train, old_support, old_route, original, both):
    with np.load(ART / CONTROL / f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(q, z["q"])
        np.testing.assert_array_equal(train, z["train"])
        new_support, new_route = z["supports"][0], z["assignments"][0]
    overlap = np.array([[len(np.intersect1d(a,b)) for b in new_support] for a in old_support])
    old_ids, match = linear_sum_assignment(overlap, maximize=True)
    np.testing.assert_array_equal(old_ids, np.arange(6))
    old_as_new = match[old_route]
    new_as_old = np.argsort(match)[new_route]
    changed = old_as_new != new_route
    # Aligned regions have already evaluated both of these counterfactual queries.
    # Refit only the alternative context for bookings whose region actually changes.
    support_only, route_only = both.copy(), original.copy()
    for c in range(6):
        for name, support, route, output in (("support",new_support[c],old_as_new,support_only),
                                            ("route",old_support[c],new_as_old,route_only)):
            mask = changed & (route == c)
            assert len(np.unique(support)) == 2048 and np.isin(support,train).all()
            output[mask] = native(OUT / f"{tag}_{name}{c}.npz",x,y,ids,support,q[mask])
    logarithm = lambda p: logit(np.clip(p, 1e-7, 1-1e-7))
    additive = both.copy()
    additive[changed] = expit((logarithm(support_only)+logarithm(route_only)-logarithm(original))[changed])
    return support_only, route_only, additive, dict(queries=len(q),route_changes=int(changed.sum()),
                  mean_context_overlap=float(np.mean(overlap[old_ids,match])/2048),old_to_new=match.tolist())


def main():
    torch.set_num_threads(1)
    ids,y,best,known,later = load_label_sensitive()
    n = len(y)
    contexts = list(representation_contexts(ids,n,known))
    results = np.full((5,n),np.nan)
    report = dict(reference=59334900,folds={},
                  method="Match the six old and new regions one-to-one by maximum overlap of training passenger IDs. Evaluate the two missing cells of the two-by-two experiment on every passenger whose matched route changed: new support on the old route and old support on the new route. Remove only the support-by-route interaction from the original quarter log-odds replacement, keeping the two measured main effects. Both single changes and the scored joint change serve as controls.",
                  gate="Stop after two folds if both pooled native and transferred gains over the scored joint model are nonpositive. At five folds require positive transferred gain over the public best, no loss against either single-change transfer, and a nonnegative late fold or three improved folds.")
    for k in (4,0,1,2,3,"full"):
        full = k == "full"
        tag = "full" if full else f"fold{k}"
        q,_,original = contexts[-1 if full else k]
        x,truth,roster,train,held,_,old_support,old_route,_ = inputs(tag)
        for a,b in ((q,held),(ids,roster),(y,truth)):
            np.testing.assert_array_equal(a,b)
        both = region_scores(CONTROL,tag,0,ids,y,q)
        just_support,just_route,additive,stats = crossed(tag,x,y,ids,q,train,old_support,old_route,original,both)
        score,sc_support,sc_route = [replay(best[q],both,v,.25,1e-7) for v in (additive,just_support,just_route)]
        if full:
            report["test"] = dict(stats,changed_vs_59334900=int(((best[q]>=.5)!=(score>=.5)).sum()))
            freeze(ids[q],best[q],both,additive,score,report,version="rank_first_additive_support_route",weight=.25)
            return
        results[:,q] = [score,sc_support,sc_route,both,additive]
        obs = np.isfinite(results[0])
        report["folds"][k] = dict(stats,delta=comparison(y[q],best[q],score))
        report["all"] = comparison(y[obs],best[:n][obs],results[0,obs])
        report["native"] = comparison(y[obs],results[3,obs],results[4,obs])
        report["support"] = comparison(y[obs],results[1,obs],results[0,obs])
        report["route"] = comparison(y[obs],results[2,obs],results[0,obs])
        report["later"] = comparison(y[later],best[:n][later],results[0,later])
        delta,raw = report["all"]["net"],report["native"]["net"]
        stop = k == 0 and max(delta,raw) <= 0
        if k == 3:
            np.testing.assert_array_equal(obs,known)
            positive = sum(f["delta"]["net"]>0 for f in report["folds"].values())
            stop = delta<=0 or min(report[key]["net"] for key in ("support","route"))<0 or (report["later"]["net"]<0 and positive<3)
        report["status"] = "retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(tag,delta,raw,report["status"],flush=True)
        if stop:
            return


if __name__ == "__main__":
    for directory in (OUT,REPORT):
        directory.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
