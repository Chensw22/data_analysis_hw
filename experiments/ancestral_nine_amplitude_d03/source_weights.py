"""Weight the legacy vote by which historical model actually supplied it."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART,load_four_member

VERSION = "rank_first_prior_by_source"


def fit(x, base, y):
    def loss(theta):
        score = base + x @ theta
        penalty = np.r_[4., np.full(len(theta)-1, 16.)]
        return (np.logaddexp(0.,score).sum()-y @ score + .5*np.sum(penalty*theta**2),
                x.T @ (expit(score)-y) + penalty*theta)
    result = minimize(loss,np.zeros(x.shape[1]),jac=True,method="L-BFGS-B",options={"ftol":1e-13})
    if not result.success:
        raise RuntimeError(result.message)
    return result.x


def main():
    ids,y,parent,known,late = load_four_member()
    n = len(y)
    with np.load(ART/"dec02_recovered_incumbent_amplitude/paired.npz") as earlier, np.load(
            ART/"ancestral_nine_amplitude_d03/sources.npz") as source:
        for z in (earlier,source):
            np.testing.assert_array_equal(z["ids"],ids)
            np.testing.assert_array_equal(z["known"],known)
        origin = earlier["origin"]
        sign = np.where(source["old"],1.,-1.)
        source_id = np.where(origin == 0,source["gate"].astype(int),origin+1)
        mirrored = earlier["mirrored_after_foundation"]
    # Missing ancestry occurs only outside the known/competition rows.
    valid = np.r_[known,np.ones(len(ids)-n,bool)]
    assert np.all(origin[valid] >= 0) and np.all(origin[~valid] == -1)
    source_count = 5
    x = sign[:,None] * np.column_stack([np.ones(len(ids)),np.eye(source_count)[source_id],mirrored])
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold,groups = z["folds"][0,:n],z["group"]
    base = logit(np.clip(parent,1e-7,1-1e-7))
    out, parameters = {}, {}
    for kind, width in (("constant",1),("source",x.shape[1])):
        p = np.full(len(ids),np.nan)
        for k in range(5):
            train = np.flatnonzero(known & ~late & (fold!=k))
            query = np.flatnonzero(known & (fold==k))
            if k == 4:
                np.testing.assert_array_equal(query,np.flatnonzero(late))
                query = np.r_[query,np.arange(n,len(ids))]
            assert not np.intersect1d(groups[train],groups[query]).size
            theta = fit(x[train,:width],base[train],y[train])
            p[query] = expit(base[query]+x[query,:width] @ theta)
        parameters[kind],out[kind] = theta,p
    scopes = dict(all=known,later=late,**{f"fold{k}":known & (fold==k) for k in range(5)})
    results = {}
    for name,before,after in (("source",parent,out["source"]),("constant",parent,out["constant"]),
                              ("vs_constant",out["constant"],out["source"])):
        results[name] = {k:comparison(y[m],before[:n][m],after[:n][m]) for k,m in scopes.items()}
        results[name]["test_changes"] = int(np.sum((before[n:]>=.5)!=(after[n:]>=.5)))
    evidence = dict(version=VERSION, reference=59260190, results=results, group_counts=np.bincount(
        source_id[:n][known],minlength=source_count).tolist(), weights=parameters["source"].tolist(),
        method="Fit the residual log odds of the legacy vote from its source: original fallback rule, nine-vote "
               "tree, or one of three later models. Include its subsequent reversal flag, with all source "
               "adjustments shrunk toward a shared vote weight. Train only on earlier out-of-booking scores.")
    print({k:(v["all"]["net"],v["later"]["net"],v["test_changes"]) for k,v in results.items()})
    (ROOT/"reports/ancestral_nine_amplitude_d03/source_weights.json").write_text(json.dumps(evidence,indent=2)+"\n")
    if results["source"]["all"]["net"] <= 0 or results["source"]["later"]["net"] < 0:
        return
    name = "proposal_"+VERSION
    a,r = ART/name, ROOT/"reports"/name
    for folder in (a,r):
        folder.mkdir(exist_ok=True)
    packet = a/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[n:],base=base[n:],design=x[n:],theta=parameters["source"])
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids[n:],z["ids"])
        p = expit(z["base"]+z["design"] @ z["theta"])
    np.testing.assert_array_equal(p,out["source"][n:])
    csv = a/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=p>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=out["source"][n:],reload_probability=p)).to_csv(
        a/"test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=n,
                    model_sha256=sha256(packet),reload_difference=0,changed=results["source"]["test_changes"])
    for d in (a,r):
        for filename,obj in (("manifest",manifest),("selection",evidence)):
            (d/f"{filename}.json").write_text(json.dumps(obj,indent=2)+"\n")


if __name__ == "__main__":
    main()
