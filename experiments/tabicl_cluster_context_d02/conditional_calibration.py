"""Estimate the incremental value of TabICL conditional on the scored passenger forecast."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.preprocessing import SplineTransformer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.conditional_committee import inputs
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_four_member

VERSION = "rank_first_tabicl_conditional_calibration"
RIDGE = 8.


def basis(fit_values, query_values):
    transform = SplineTransformer(n_knots=4,knots="quantile",degree=2,include_bias=True,
                                  extrapolation="constant").fit(fit_values[:,None])
    return transform.transform(fit_values[:,None]),transform.transform(query_values[:,None])


def overlap_basis(anchor,alternative):
    return (anchor[:,:,None]*alternative[:,None,:]).reshape(len(anchor),-1)


def fit(base,design,y):
    def loss(coefficients):
        logits = base + design @ coefficients
        return (np.logaddexp(0.,logits).sum()-y @ logits + .5*RIDGE*(coefficients @ coefficients),
                design.T @ (expit(logits)-y)+RIDGE*coefficients)
    result = minimize(loss,np.zeros(design.shape[1]),jac=True,method="L-BFGS-B",options={"ftol":1e-13})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main():
    ids,y,parent,known,late = load_four_member()
    n = len(y)
    logits,_ = inputs(ids,n,parent,known)
    baseline = logits[:,0]
    contrast = logits[:,2] - baseline
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold,groups = z["folds"][0,:n],z["group"]
    predictions = {k:np.full(len(ids),np.nan) for k in ("marginal","conditional","increment")}
    for k in range(5):
        t = np.flatnonzero(known & ~late & (fold!=k))
        q = np.flatnonzero(known & (fold==k))
        if k==4:
            np.testing.assert_array_equal(q,np.flatnonzero(late))
            q = np.r_[q,np.arange(n,len(ids))]
        assert not np.intersect1d(groups[t],groups[q]).size
        a,qa = basis(baseline[t],baseline[q])
        b,qb = basis(contrast[t],contrast[q])
        # Center at the training average so that the conditional model includes
        # the same anchor spline as its control and regularizes it identically.
        frequency = b.mean(0)
        design = np.column_stack([a,overlap_basis(a,b-frequency)])
        query = np.column_stack([qa,overlap_basis(qa,qb-frequency)])
        marginal = fit(baseline[t],a,y[t])
        conditional = fit(baseline[t],design,y[t])
        old_shift,new_shift = qa @ marginal, query @ conditional
        predictions["marginal"][q] = expit(baseline[q]+old_shift)
        predictions["conditional"][q] = expit(baseline[q]+new_shift)
        predictions["increment"][q] = expit(baseline[q]+(new_shift-old_shift))
    scopes = dict(all=known,later=late,**{f"fold{k}":known & (fold==k) for k in range(5)})
    results = {name:{key:comparison(y[m],parent[:n][m],p[:n][m]) for key,m in scopes.items()}
               for name,p in predictions.items()}
    p = predictions["increment"][n:]
    changes = int(np.sum((p>=.5)!=(parent[n:]>=.5)))
    selection = dict(version=VERSION,reference=59260190,results=results,test_changes=changes,ridge=RIDGE,
                     method="Four-quantile quadratic spline of the scored log odds and its disagreement with "
                            "the protected four-view regional TabICL score. Learn the residual on earlier "
                            "held bookings only. Apply the difference from the same anchor-only spline.")
    (ROOT/"reports/tabicl_four_view_d03/conditional_calibration.json").write_text(json.dumps(selection,indent=2)+"\n")
    print(changes,{k:(v["all"]["net"],v["later"]["net"]) for k,v in results.items()})
    if results["increment"]["all"]["net"]<=0 or results["increment"]["later"]["net"]<0 or not changes:
        return
    folder,signed = ART/("proposal_"+VERSION),ROOT/"reports"/("proposal_"+VERSION)
    for dest in (folder,signed):
        dest.mkdir(exist_ok=True)
    packet = folder/"prediction_packet.npz"
    test = q>=n
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[n:],base=baseline[n:],marginal=marginal,conditional=conditional,
                            anchor_basis=qa[test],joint_basis=query[test])
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids[n:])
        restored = expit(z["base"]+(z["joint_basis"]@z["conditional"]-z["anchor_basis"]@z["marginal"]))
    np.testing.assert_allclose(p,restored,rtol=0,atol=1e-14)
    np.testing.assert_array_equal(p>=.5,restored>=.5)
    independent = expit(baseline[n:]+(query[test]@conditional-qa[test]@marginal))
    np.testing.assert_array_equal(independent,restored)
    csv = folder/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=independent>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=independent,reload_probability=restored)).to_csv(
        folder/"test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=n,
                    model_sha256=sha256(packet),reload_difference=0,changed=changes)
    for dest in (folder,signed):
        for filename,obj in (("manifest",manifest),("selection",selection)):
            (dest/f"{filename}.json").write_text(json.dumps(obj,indent=2)+"\n")


if __name__ == "__main__":
    main()
