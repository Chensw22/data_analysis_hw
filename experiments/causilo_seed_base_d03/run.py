"""Replace the full-context base of scored submission 59260190 with the two-seed mean."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import ART, CLIP, PARENT, comparison, load_test, load_validation
from kaggle_workflow import sha256
from prepare_causilo_first_release import combine
from scored_context_incumbent import load_four_member

SEEDS=ART/"causilo_seed17771_d02"
REPORT=ROOT/"reports/causilo_seed_base_d03"


def odds(p):
    return logit(np.clip(p,CLIP,1-CLIP))


def score(base,vote,cluster1,ordinary1,cluster4,ordinary4):
    first=combine(base,vote,2)
    light_delta=odds(cluster1)-odds(ordinary1)
    light=expit(odds(first)+.5*light_delta)
    return expit(odds(light)+.5*((odds(cluster4)-odds(ordinary4))-light_delta))


def calibrate(direction,offset,y):
    # Shrink the seed weight towards one-half with a fixed unit-variance Gaussian penalty.
    def objective(weight):
        p=offset+weight*direction
        return np.sum(np.logaddexp(0,p)-y*p)+.5*(weight-.5)**2
    return float(minimize_scalar(objective,bounds=(0,1),method="bounded").x)


def evaluate():
    ids,y,parent,known,later=load_four_member()
    n=len(y)
    sampled,base,expert,fold=load_validation(ids,y,known)
    sampled_test,base_test,expert_test=load_test(ids,n)
    rows=np.r_[known,np.ones(len(ids)-n,bool)]
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        group,reserved=z["group"],z["reserved"][:n]
        all_folds=z["folds"][0]
    with np.load(SEEDS/"aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["seed441"][:n],base)
        second=z["seed17771"][:n]
    for k in range(5):
        with np.load(SEEDS/f"fold{k}.npz") as z:
            q=np.flatnonzero(all_folds==k)
            t=np.flatnonzero((fold!=k)&~reserved)
            np.testing.assert_array_equal(z["ids"],ids[q])
            np.testing.assert_array_equal(z["train"],t)
            assert not np.intersect1d(group[t],group[q]).size and int(z["seed"])==17771
            np.testing.assert_array_equal(second[q[q<n]],z["probability"][q<n])
    with np.load(SEEDS/"fullfit.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids[n:])
        np.testing.assert_array_equal(z["train"],np.arange(n))
        assert int(z["seed"])==17771
        second_test=z["probability"]
    source=SEEDS/"seed17771_fullfit_probabilities.csv"
    saved=json.loads((ROOT/"reports/causilo_seed17771_d02/fullfit.json").read_text())
    assert sha256(source)==saved["outputs"]["seed17771"]["probability_sha256"]
    np.testing.assert_array_equal(pd.read_csv(source).PassengerId,ids[n:])
    np.testing.assert_allclose(pd.read_csv(source).probability,second_test,atol=5e-8,rtol=0)
    with np.load(ART/"dec02_audit_exact_profile_donors/aligned.npz") as h, np.load(
            ART/"causilo_cluster_context_d02/aligned.npz") as one, np.load(ART/PARENT/"prediction_packet.npz") as full:
        np.testing.assert_array_equal(h["ids"],ids)
        votes=h["parent"]
        local_controls=(votes[:n],one["conditioned"],one["original"],expert,sampled)
        test_controls=(votes[n:],full["cluster1"],full["ordinary1"],expert_test,sampled_test)
    def apply_base(local_seed,test_seed):
        return np.r_[score(local_seed,*local_controls),score(test_seed,*test_controls)]
    previous=apply_base(base,base_test)
    np.testing.assert_array_equal(previous[rows],parent[rows])
    mean=apply_base((base+second.astype(float))/2,(base_test+second_test.astype(float))/2)
    alternate=apply_base(second.astype(float),second_test.astype(float))
    base=np.r_[base,base_test]
    second=np.r_[second,second_test]
    disagree=(base>=.5)!=(second>=.5)
    diff=odds(alternate)-odds(previous)
    offset=odds(previous)
    weights=np.zeros(len(ids))
    active=known & disagree[:n]
    for k in range(5):
        q=np.flatnonzero(active & (fold==k))
        if k==4:
            fit=np.flatnonzero(active & ~later)
            # All early-fold base estimators excluded every late order.
            assert np.all(reserved[later]) and not np.intersect1d(group[q],group[fit]).size
            weights[q]=calibrate(diff[fit],offset[fit],y[fit])
        else:
            # Each calibration prediction came from a model excluding this entire outer fold.
            # Leave the query's complete booking out of the calibration fit as well.
            for booking in np.unique(group[q]):
                fit=q[group[q]!=booking]
                weights[q[group[q]==booking]]=calibrate(diff[fit],offset[fit],y[fit])
    deployment_weight=calibrate(diff[:n][active],offset[:n][active],y[active])
    weights[n:]=np.where(disagree[n:],deployment_weight,0.)
    calibrated=np.where(disagree,expit(offset+weights*diff),previous)
    predictions={"arithmetic_mean":mean,"disagreement_calibration":calibrated}
    data=dict(reference=59260190,disagreement_count=int(active.sum()),fitted_test_weight=deployment_weight,
              calibration="Single log-odds interpolation coefficient fitted in [0,1] with unit penalty centered "
              "at 0.5, acting only where the two raw seeds disagree. Earlier folds: same outer fit, leave query "
              "booking out; later fold: fit only on early disagreement orders. Champion offset retains all controls.",
              variants={})
    for name,p in predictions.items():
        def summarize(mask):
            take=np.flatnonzero(mask)
            return comparison(y[take],parent[take],p[take])
        flip=(p[n:]>=.5)!=(parent[n:]>=.5)
        data["variants"][name]=dict(folds={str(k):summarize(known & (fold==k)) for k in range(5)},
               all=summarize(known),early=summarize(known & ~later),later=summarize(later),
               disputed=summarize(active),test_changes=int(flip.sum()),to_true=int((flip&(p[n:]>=.5)).sum()),
               to_false=int((flip&(p[n:]<.5)).sum()))
    data["test_seed_disagreements"]=int(disagree[n:].sum())
    data["raw_seed_disagreements"]={}
    for name,mask in [("all",active),("early",active & ~later),("later",active & later)]:
        take=np.flatnonzero(mask)
        data["raw_seed_disagreements"][name]=dict(rows=len(take),correct_441=int(((base[take]>=.5)==y[take]).sum()),
              correct_17771=int(((second[take]>=.5)==y[take]).sum()),correct_champion=int(((parent[take]>=.5)==y[take]).sum()))
    REPORT.mkdir(exist_ok=True)
    (REPORT/"results.json").write_text(json.dumps(data,indent=2)+"\n")
    for name,r in data["variants"].items():
        print(name,r["all"],r["later"],r["test_changes"],flush=True)


if __name__=="__main__":
    evaluate()
