"""Count new disagreements on the 59-model unanimous subset using the actual evaluated rows."""
from pathlib import Path
import json
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.error_coverage_d04.run import panels
from scored_context_incumbent import ART, load_crossed_region


def additional_forecasts(ids,y,known):
    n=len(y)
    new={}
    def put(name,q,p):
        v=new.setdefault(name,np.full(n,np.nan))
        assert np.isnan(v[q]).all() and np.isfinite(p).all() and np.all(known[q])
        v[q]=p
    for k in (4,0,1,2,3):
        tag=f"fold{k}"
        for study,prefix in (("tabpfn_v2_matched_regions_d04","tabpfn_v2"),
                             ("tabicl_v11_context_d04","tabicl_v11")):
            with np.load(ART/"tabicl_row_representation_d03"/f"{tag}_geometry.npz") as plan:
                q,anchor,route,supports=plan["query"],plan["anchor"],plan["assign"],plan["support"]
            with np.load(ART/study/f"{tag}_ordinary.npz") as z:
                for key,value in (("ids",ids[q]),("q",q),("support",ids[anchor]),("labels",y[anchor])):
                    np.testing.assert_array_equal(z[key],value)
                put(prefix+"_ordinary",q,z["p"])
            for c,s in enumerate(supports):
                selected=q[route==c]
                with np.load(ART/study/f"{tag}_region{c}.npz") as z:
                    for key,value in (("ids",ids[selected]),("q",selected),("support",ids[s]),("labels",y[s])):
                        np.testing.assert_array_equal(z[key],value)
                    put(prefix+"_local",selected,z["p"])
        with np.load(ART/"tabicl_service_hurdles_d04"/f"{k}.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids[z["q"]])
            for p,name in zip(z["p"],("used_flags","hurdles"),strict=True):
                put("tabicl2_"+name,z["q"][z["mask"]],p)
        with np.load(ART/"tabpfn_v1_local_d04"/f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["ids"],ids[z["ask"]])
            put("tabpfn_v1_personal",z["ask"],z["p"][1])
        if k in (4,0):
            with np.load(ART/"tabforest_d04"/f"{tag}.npz") as z:
                np.testing.assert_array_equal(z["ids"],ids[z["q"]])
                put("tabforest_readout",z["q"],z["p"][0])
            for c in range(6):
                with np.load(ART/"causilo_sixteen_regions_d04"/f"{tag}_{c}.npz") as z:
                    np.testing.assert_array_equal(z["ids"],ids[z["q"]])
                    put("causilo16",z["q"],z["p"])
            with np.load(ART/"causilo_passenger_context_d04"/f"{tag}.npz") as z, np.load(
                    ART/"causilo_passenger_context_d04"/f"{tag}_plan.npz") as plan:
                np.testing.assert_array_equal(z["ids"],ids[plan["ask"]])
                put("causilo_personal",plan["ask"],z["p"][1])
    return new


def main():
    ids,y,champ,known,_=load_crossed_region()
    frame,original,added=panels(ids,y,champ,known)
    prior=np.column_stack([original,*[p>=.5 for p in added.values()]])
    assert prior.shape==(known.sum(),59)
    agreed=(prior==prior[:,:1]).all(1)
    wrong=prior[:,0]!=y[known]
    assert int((agreed&wrong).sum())==472
    new=additional_forecasts(ids,y,known)
    full=[name for name,v in new.items() if np.isfinite(v).sum()==known.sum()]
    assert len(full)==4
    # A model with no prediction for a row casts no vote. Families are counted once regardless of views.
    dissent={name:agreed & np.isfinite(v[known]) & ((v[known]>=.5)!=prior[:,0]) for name,v in new.items()}
    def counts(signal):
        return dict(correct_changes=int((signal&wrong).sum()),harmful_changes=int((signal&~wrong).sum()))
    family_groups={"TabPFN_v2":["tabpfn_v2_ordinary","tabpfn_v2_local"],
                   "TabICL":["tabicl_v11_ordinary","tabicl_v11_local","tabicl2_used_flags","tabicl2_hurdles"],
                   "TabPFN_v1":["tabpfn_v1_personal"],"TabForestPFN":["tabforest_readout"],
                   "Causilo":["causilo16","causilo_personal"]}
    votes=np.column_stack([np.logical_or.reduce([dissent[k] for k in methods])
                           for methods in family_groups.values()])
    num=votes.sum(axis=1)
    union=num>0
    covered=np.logical_or.reduce([dissent[name] for name in full])
    report=dict(prior_models=59,comparable_rows=int(known.sum()),unanimous_rows=int(agreed.sum()),
                prior_unanimous_wrong=int((agreed&wrong).sum()),complete_five_fold_forecasts=full,
                by_forecast={name:dict(evaluated=int(np.isfinite(v).sum()),**counts(dissent[name]))
                             for name,v in new.items()},
                full_only=counts(covered), including_partial=counts(union),
                surviving_unanimous_errors=int((agreed&wrong&~union).sum()),
                groups_for_counting=family_groups,
                at_least_groups={str(i):counts(num>=i) for i in range(1,len(family_groups)+1)},
                by_cohort={},
                interpretation="The original model panel and research choices have repeatedly used these historical splits. This inventory counts disagreements in the source packets. Partial pilots cover only their evaluated passengers. Correct changes require the held label for scoring. No public test label or submission score is used.")
    for cohort in frame.cohort.unique():
        m=frame.cohort.to_numpy()==cohort
        report["by_cohort"][cohort]=dict(prior=int((agreed&wrong&m).sum()),remaining=int((agreed&wrong&~union&m).sum()),
                                         **counts(union&m))
    out=ROOT/"reports/error_coverage_d04"
    (out/"independent_families.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["full_only"],report["including_partial"],report["surviving_unanimous_errors"],flush=True)


if __name__=="__main__":
    main()
