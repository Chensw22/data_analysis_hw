"""Use two context weights for passengers with the same travelling-party status as the query."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03 import booking_multiplicity as common
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_four_member

TAG="causilo_matched_booking_multiplicity_d03"
OUT=ART/TAG
REPORT=ROOT/"reports"/TAG


def main():
    x,y,groups,ids=load_manifest()
    roster,truth,parent,known,later=load_four_member()
    np.testing.assert_array_equal(ids,roster)
    np.testing.assert_array_equal(y,truth)
    n=len(y)
    solo=x.BookingSize.to_numpy()==1
    with np.load(DESIGN/"design.npz") as design:
        np.testing.assert_array_equal(design["ids"],ids)
        folds,reserved=design["folds"][0,:n],design["reserved"][:n]
    forecast=np.full(n,np.nan)
    results=dict(reference=59260190,folds={},method="Double the frequency of single-person bookings when scoring a solo passenger and of accompanied passengers when scoring a member of a party. Both contrasts use the class-preserving shuffled frequencies fitted on identical support rows; all eligible bookings are retained. Apply half of the conditional-versus-shuffled log-odds difference to the scored parent.",
                 pilot="Evaluate later and early fold zero first. Complete five folds unless both solo and accompanied contrasts harm accuracy in the pilot. Full fit requires a gain over the champion on five folds.")
    factory=model_factory("causilo_full")
    for k in (4,0,1,2,3,"full"):
        train=np.arange(n) if k=="full" else np.flatnonzero(~reserved & (folds!=k))
        q=np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (folds==k))
        assert not np.intersect1d(groups[train],groups[q]).size
        weights,shuffled=common.counts(groups[train],y[train])
        np.testing.assert_array_equal(weights,1+solo[train].astype(int))
        # Existing common-study arrays are aligned to all queries. Each is fit
        # on the identical training rows and all target queries remain held out.
        a=common.infer(factory,x,y,ids,train,q,weights,common.OUT/f"{k}_bookings.npz")
        b=common.infer(factory,x,y,ids,train,q,shuffled,common.OUT/f"{k}_shuffled.npz")
        subset=q[~solo[q]]
        region=common.infer(factory,x,y,ids,train,subset,3-weights,OUT/f"{k}_parties.npz")
        placebo=common.infer(factory,x,y,ids,train,subset,3-shuffled,OUT/f"{k}_shuffled.npz")
        real,random=a.copy(),b.copy()
        real[~solo[q]],random[~solo[q]]=region,placebo
        pred=replay(parent[q],random,real,.5,1e-7)
        if k=="full":
            results["status"]="full_fit"
            results["changes_on_test"]=int(((pred>=.5)!=(parent[q]>=.5)).sum())
        else:
            forecast[q]=pred
            observed=np.isfinite(forecast)
            results["folds"][k]=dict(native=comparison(y[q],random,real),transfer=comparison(y[q],parent[q],pred))
            cohorts=dict(overall=observed,solo=observed&solo[:n],accompanied=observed&~solo[:n],later=later)
            for name,m in cohorts.items():
                results[name]=comparison(y[m],parent[:n][m],forecast[m])
            if k==3:
                np.testing.assert_array_equal(known,observed)
            if (k==0 and max(results[name]["net"] for name in ("solo","accompanied"))<0) or (k==3 and results["overall"]["net"]<=0):
                results["status"]="retired"
        (REPORT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(k,results["overall"]["net"],results["solo"]["net"],results["accompanied"]["net"],flush=True)
        if results.get("status")=="retired":
            break


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
