"""Fit convex weights for three pretrained model families conditional on observed spending."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit,logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256,validate_submission
from scored_context_incumbent import ART,load_four_member

VERSION = "rank_first_spending_weighted_committee"
FEES = ["RoomService","FoodCourt","ShoppingMall","Spa","VRDeck"]
EXPERTS = ["scored_parent","global_causilo","local_four_view_tabicl","tabfm"]


def convex_weights(x,y,prior):
    def objective(w):
        logits = x @ w
        difference = w-prior
        return (np.logaddexp(0.,logits).sum()-y @ logits+8*(difference @ difference),
                x.T @ (expit(logits)-y)+16*difference)
    fit = minimize(objective,prior,jac=True,method="SLSQP",bounds=[(0.,1.)]*len(prior),
                   constraints=[dict(type="eq",fun=lambda w:w.sum()-1.,jac=lambda w:np.ones(len(w)))],
                   options={"ftol":1e-9,"maxiter":100})
    if not fit.success:
        raise RuntimeError(fit.message)
    return fit.x


def inputs(ids,n,parent,known):
    frame = pd.concat([pd.read_csv(ROOT/f"data/official/{part}.csv",usecols=["PassengerId",*FEES])
                       for part in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    paid = frame[FEES].gt(0).any(axis=1)
    category = np.where(paid,0,np.where(frame[FEES].notna().all(axis=1),1,2))
    with np.load(ART/"dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        prior = np.where(z["parent"],np.log(2.),-np.log(2.))
    with np.load(ART/"causilo_full_d02/aligned.npz") as z, np.load(
            ART/"proposal_rank_first_causilo_incumbent/prediction_packet.npz") as full:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(full["ids"],ids[n:])
        raw = np.r_[z["causilo_full"][:n],full["raw"]]
    with np.load(ART/"tabfm_1_1_d02/four_member_all_probabilities.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["known"],known)
        google = np.full(len(ids),np.nan)
        google[:n][known] = z["comparable_probability"]
        google[n:] = z["test_probability"]
    local = np.full(len(ids),np.nan)
    directory = ART/"tabicl_four_view_d03"
    for tag in ("fold0","fold1","fold2","fold3","fold4","full"):
        for i in range(6):
            with np.load(directory/f"{tag}_cluster{i}.npz") as z:
                q = z["query"]
                assert np.isnan(local[q]).all()
                local[q] = z["p"]
    observed = np.r_[known,np.ones(len(ids)-n,bool)]
    assert np.isfinite(local[observed]).all() and np.isfinite(google[observed]).all()
    def odds(p):
        return logit(np.clip(p,1e-7,1-1e-7))
    matrix = np.column_stack([odds(parent),odds(raw)+prior,odds(local)+prior,odds(google)+prior])
    return matrix,category


def main():
    ids,y,parent,known,late = load_four_member()
    n = len(y)
    x,category = inputs(ids,n,parent,known)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold,group = z["folds"][0,:n],z["group"]
    common,regional = (np.full(len(ids),np.nan) for _ in range(2))
    for k in range(5):
        train = np.flatnonzero(known & ~late & (fold!=k))
        query = np.flatnonzero(known & (fold==k))
        if k == 4:
            np.testing.assert_array_equal(query,np.flatnonzero(late))
            query = np.r_[query,np.arange(n,len(ids))]
        assert not np.intersect1d(group[train],group[query]).size
        pooled = convex_weights(x[train],y[train],np.array([1.,0.,0.,0.]))
        common[query] = expit(x[query] @ pooled)
        weights = []
        for c in range(3):
            sub = train[category[train]==c]
            w = convex_weights(x[sub],y[sub],pooled)
            weights.append(w)
        weights = np.stack(weights)
        regional[query] = expit(np.sum(x[query]*weights[category[query]],axis=1))
    scopes = dict(all=known,later=late,**{f"fold{k}":known & (fold==k) for k in range(5)})
    results = {name:{k:comparison(y[m],a[:n][m],b[:n][m]) for k,m in scopes.items()}
               for name,a,b in (("pooled",parent,common),("regional",parent,regional),("vs_pooled",common,regional))}
    changes = int(np.sum((regional[n:]>=.5)!=(parent[n:]>=.5)))
    evidence = dict(version=VERSION,reference=59260190, experts=EXPERTS,results=results,weights=weights.tolist(),
                    common_weights=pooled.tolist(), test_changes=changes,
                    method="Three predefined billing conditions: known positive charges, all five observed zero, "
                           "or incomplete bills without a positive charge. The same signed old vote accompanies "
                           "each raw alternative. Fit convex weights on earlier held bookings and shrink each "
                           "group toward the pooled weights.")
    (ROOT/"reports/tabicl_four_view_d03/conditional_committee.json").write_text(json.dumps(evidence,indent=2)+"\n")
    print(changes,{s:(v["all"]["net"],v["later"]["net"]) for s,v in results.items()},weights, flush=True)
    if results["regional"]["all"]["net"] <= 0 or results["regional"]["later"]["net"] < 0:
        return
    a,r = ART/("proposal_"+VERSION),ROOT/"reports"/("proposal_"+VERSION)
    for dest in (a,r):
        dest.mkdir(exist_ok=True)
    packet = a/"prediction_packet.npz"
    if not packet.exists():
        np.savez_compressed(packet,ids=ids[n:],logits=x[n:],category=category[n:],weights=weights)
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"],ids[n:])
        restored = expit(np.sum(z["logits"]*z["weights"][z["category"]],axis=1))
    np.testing.assert_array_equal(regional[n:],restored)
    csv = a/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids[n:],Transported=restored>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids[n:],probability=regional[n:],reload_probability=restored)).to_csv(
        a/"test_probabilities.csv",index=False)
    manifest = dict(**validate_submission(csv,ROOT/"data/official/test.csv"),version=VERSION,training_rows=n,
                    model_sha256=sha256(packet),reload_difference=0,changed=changes)
    for d in (a,r):
        for filename,obj in (("manifest",manifest),("selection",evidence)):
            (d/f"{filename}.json").write_text(json.dumps(obj,indent=2)+"\n")


if __name__ == "__main__":
    main()
