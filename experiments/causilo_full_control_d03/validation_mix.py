"""Measure how the booking and billing mix of each validation cohort compares with the test roster."""
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.paired_base_eight_region import component_scores
from scored_context_incumbent import ART, load_four_member, load_representation

REPORT = ROOT / "reports/rank_first/validation_mix.json"
REPLICATES = 2000


def cohort(groups, cells, differences, test_mass):
    _, inv = np.unique(groups,return_inverse=True)
    counts = np.bincount(cells,minlength=8)
    result = dict(rows=len(cells),bookings=int(inv.max()+1),passengers_with_companions=int(np.sum(cells%2==1)),
                  cell_counts=counts.tolist(),common_support_mass=float(test_mass[counts>0].sum()))
    if not np.all(counts[test_mass>0]>0):
        return result
    per_row = np.divide(test_mass, counts, out=np.zeros(8), where=counts>0)[cells]
    np.testing.assert_allclose(per_row.sum(),1.)
    result["row_effective_sample_size"] = float(1/(per_row@per_row))
    # One draw per booking keeps co-travellers' gains, errors and features together.
    matrix = np.zeros((inv.max()+1,8),dtype=float)
    np.add.at(matrix,(inv,cells),1.)
    tables = []
    for delta in differences.values():
        by_group = np.zeros_like(matrix)
        np.add.at(by_group,(inv,cells),delta)
        tables.append(by_group)
    rng = np.random.default_rng(81203)
    samples=[]
    for start in range(0,REPLICATES,50):
        weights = rng.exponential(size=(min(50,REPLICATES-start),len(matrix)))
        mass = weights@matrix
        group_weights = np.divide(test_mass[None,:],mass,out=np.zeros_like(mass),where=mass>0)
        samples.append(np.stack([np.sum((weights@table)*group_weights,axis=1) for table in tables],axis=1))
    interval = np.quantile(100*np.concatenate(samples),[.025,.975],axis=0)
    results={}
    for i,(name,delta) in enumerate(differences.items()):
        results[name]=dict(fixed=int(np.sum(delta==1)),harmed=int(np.sum(delta==-1)),
                           raw_delta_pp=float(100*delta.mean()),standardized_delta_pp=float(100*(per_row@delta)),
                           booking_weight_interval_pp=interval[:,i].tolist())
    result["paired"]=results
    return result


def main():
    ids,y,p,known,later=load_four_member()
    _,_,representation,_,_=load_representation()
    first,second,joint,_=component_scores(ids,y,p,known)
    n=len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as records:
        np.testing.assert_array_equal(ids,records["ids"])
        group,cells=records["group"],records["cells"]
    unique,index,size=np.unique(group,return_inverse=True,return_counts=True)
    assert np.all((cells%2==1)==(size[index]>1))
    assert not np.intersect1d(group[:n],group[n:]).size
    np.testing.assert_array_equal(np.unique(cells),np.arange(8))
    target=np.bincount(cells[n:],minlength=8)
    base=(p[:n]>=.5)==y
    delta={name:((score[:n]>=.5)==y).astype(int)-base.astype(int) for name,score in
           (("paired_target_views",first),("eight_regional",second),("both",joint),("row_representation",representation))}
    report=dict(reference=59260190,test_rows=len(ids)-n,test_cell_counts=target.tolist(),
                test_passengers_with_companions=int((size[index][n:]>1).sum()),replicates=REPLICATES,
                estimand="Paired change in accuracy standardized to the observed test distribution of the eight pre-existing booking-size and spending cells. Bayesian bootstrap weights are shared within bookings. Intervals condition on the fitted forecasts; repeated model selection and refitting uncertainty are outside their scope.",
                cell_definition="Each pair is solo then accompanied. In order: asleep with no observed spend, other no observed spend, spending in both service categories, other observed spend.",
                cohorts={})
    for name,mask in (("all_known",known),("earlier",known & ~later),("later",later)):
        report["cohorts"][name]=cohort(group[:n][mask],cells[:n][mask],{key:d[mask] for key,d in delta.items()},target/target.sum())
    REPORT.write_text(json.dumps(report,indent=2)+"\n")
    for name,section in report["cohorts"].items():
        print(name,section["rows"],section["passengers_with_companions"],round(section["row_effective_sample_size"]),
              {k:round(v["standardized_delta_pp"],4) for k,v in section["paired"].items()})


if __name__=="__main__":
    with threadpool_limits(1):
        main()
