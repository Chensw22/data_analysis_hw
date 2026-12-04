"""Test whether passenger overlap accounts for redundant regional log-odds evidence."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_four_member, load_crossed_region

OUT = ART/"regional_overlap_d04"
REPORT = ROOT/"reports"/OUT.name
VERSION = "rank_first_regional_support_overlap"
CLIP = 1e-7


def shuffled_by_booking(values, groups, ids, seed=441):
    """Permute whole passenger vectors between equal-size bookings (fixed-point-free where possible)."""
    unique, first, sizes = np.unique(groups, return_index=True, return_counts=True)
    assert np.all(first == np.r_[0, sizes.cumsum()[:-1]])
    assert np.all(ids[1:] > ids[:-1])
    rng = np.random.default_rng(seed)
    src = np.arange(len(values))
    for size in np.unique(sizes):
        slots = np.flatnonzero(sizes == size)
        if len(slots) > 1:
            order = rng.permutation(slots)
            dest = first[order, None] + np.arange(size)
            source = first[np.roll(order, 1), None] + np.arange(size)
            src[dest] = source
    np.testing.assert_array_equal(np.sort(src), np.arange(len(src)))
    return values[src], src


def region_data(tag, q, ids, groups, allowed):
    paths = (ART/"causilo_four_member_context_d02", ART/"causilo_eight_context_members_d03",
             ART/"tabicl_row_representation_d03")
    with np.load(paths[0]/f"{tag}_ordinary.npz") as f:
        np.testing.assert_array_equal(f["query"], q)
        if tag == "full":
            signed = ART/"proposal_rank_first_four_member_cluster_exploratory/prediction_packet.npz"
            with np.load(signed) as original:
                causilo_ordinary = original["ordinary4"]
        else:
            with np.load(paths[0]/"aligned.npz") as original:
                causilo_ordinary = original["ordinary4"][q]
        np.testing.assert_array_equal(causilo_ordinary, f["p"])
    with np.load(ART/"tabicl_four_view_d03"/f"{tag}_ordinary.npz") as f:
        np.testing.assert_array_equal(f["query"], q)
        tabicl_ordinary = f["p"]
    ca4, ca8, ti4 = (np.full(len(q),np.nan) for _ in range(3))
    causilo_region, tabicl_region = np.full(len(q),-1), np.full(len(q),-1)
    supports = [[], []]
    for cluster in range(6):
        filename = f"{tag}_cluster{cluster}.npz"
        old = paths[0]/filename
        with np.load(old) as four, np.load(paths[1]/filename) as eight:
            rows,s = four["query"],four["train"]
            assert str(eight["source_sha256"]) == sha256(old)
            np.testing.assert_array_equal(eight["q"],rows)
            np.testing.assert_array_equal(eight["ids"],ids[rows])
            slots = np.searchsorted(q,rows)
            np.testing.assert_array_equal(q[slots],rows)
            assert (causilo_region[slots] < 0).all()
            ca4[slots],ca8[slots],causilo_region[slots] = four["p"],eight["p"],cluster
            supports[0].append(s)
        with np.load(paths[2]/filename) as expert:
            rows,s = expert["query"],expert["support"]
            slots = np.searchsorted(q,rows)
            np.testing.assert_array_equal(q[slots],rows)
            assert (tabicl_region[slots] < 0).all()
            ti4[slots],tabicl_region[slots] = expert["p"],cluster
            supports[1].append(s)
    assert (causilo_region>=0).all() and (tabicl_region>=0).all()
    with np.load(paths[2]/f"{tag}_geometry.npz") as geo:
        np.testing.assert_array_equal(geo["assign"],tabicl_region)
        np.testing.assert_array_equal(geo["support"],np.array(supports[1]))
    for scheme in supports:
        for s in scheme:
            assert len(np.unique(s)) == len(s) == 2048 and np.isin(s,allowed).all()
            assert not np.intersect1d(groups[s],groups[q]).size
    shared = np.array([[len(np.intersect1d(a,b,assume_unique=True)) for b in supports[1]] for a in supports[0]])
    intersections = shared[causilo_region,tabicl_region]
    jaccard = intersections / (4096-intersections)
    return dict(ca4=ca4,ca8=ca8,ti4=ti4,ca_ordinary=causilo_ordinary,ti_ordinary=tabicl_ordinary,
                ca_region=causilo_region,ti_region=tabicl_region,ca_support=np.array(supports[0]),
                ti_support=np.array(supports[1]),intersection_matrix=shared,jaccard=jaccard)


def attenuate(parent, amount, factor):
    result = parent.copy()
    rows = (amount != 0) & (factor != 0)
    result[rows] = expit(logit(parent[rows])-amount[rows]*factor[rows])
    return result


def main():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids,y,base,known,later = load_four_member()
    roster,truth,best,mask,_ = load_crossed_region()
    for a,b in ((ids,roster),(y,truth),(known,mask)):
        np.testing.assert_array_equal(a,b)
    n = len(y)
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(ids,design["ids"])
        group,fold,reserved = design["group"],design["folds"][0,:n],design["reserved"][:n]
    updated = {name:np.full(len(ids),np.nan) for name in ("actual","mean","shuffled")}
    table = dict(reference=59326492,method="Subtract Jaccard of the two 2048-person regional supports times the smaller signed absolute half-logit regional contrast when both contrasts agree; keep all other evidence unchanged.",
                 controls="Query-passenger mean overlap for each split, and fixed seed 441 permutation within equal observed booking sizes in that split. Within each size, form a cycle after shuffling bookings; within each booking keep observed passenger order.",
                 gate="Freeze only for positive pooled net correct against the scored parent, mean and shuffled controls.",folds={})
    odds = lambda p: logit(np.clip(p,CLIP,1-CLIP))
    for k in (0,1,2,3,4,"full"):
        tag = "full" if k=="full" else f"fold{k}"
        q = np.arange(n,len(ids)) if k=="full" else np.flatnonzero(known & (fold==k))
        allowed = np.arange(n) if k=="full" else np.flatnonzero((fold!=k)&~reserved)
        data = region_data(tag,q,ids,group,allowed)
        intermediate = replay(base[q],data["ca4"],data["ca8"],.5,CLIP)
        reference = replay(intermediate,data["ti_ordinary"],data["ti4"],.5,CLIP)
        np.testing.assert_array_equal(reference,best[q])
        a = .5*(odds(data["ca8"])-odds(data["ca_ordinary"]))
        b = .5*(odds(data["ti4"])-odds(data["ti_ordinary"]))
        concordant = a*b > 0
        amount = np.where(concordant,np.sign(a)*np.minimum(np.abs(a),np.abs(b)),0.)
        actual = data["jaccard"]
        shuffled,donor = shuffled_by_booking(actual,group[q],ids[q])
        factors = dict(actual=actual,mean=np.full(len(actual),actual.mean()),shuffled=shuffled)
        for name,factor in factors.items():
            edited = attenuate(reference, amount, factor)
            np.testing.assert_array_equal(edited[~concordant],reference[~concordant])
            assert np.isfinite(edited).all()
            updated[name][q] = edited
        info = dict(rows=len(q),concordant=int(concordant.sum()),overlap_min=float(actual.min()),
                    overlap_max=float(actual.max()),overlap_mean=float(actual.mean()),
                    shuffled_different=int((actual!=shuffled).sum()), distinct_support_pairs=int(len(np.unique(
                        data["ca_region"]*6+data["ti_region"]))),donor_from_other_booking=int((group[q]!=group[q[donor]]).sum()))
        if k != "full":
            info["vs_champion"] = {name:comparison(y[q],reference,prob[q]) for name,prob in updated.items()}
        else:
            info["test_changes"] = {name:int(((prob[q]>=.5)!=(reference>=.5)).sum()) for name,prob in updated.items()}
        table["folds"][tag] = info
        np.savez_compressed(OUT/f"{tag}.npz",query=q,ids=ids[q],parent=reference,concordant=concordant,
                            amount=amount,ca_delta=a,ti_delta=b,shuffled_source=q[donor],
                            **data,**{name:prob[q] for name,prob in updated.items()})
    vs_champ = {name:comparison(y[known],best[:n][known],prob[:n][known]) for name,prob in updated.items()}
    vs_control = {name:comparison(y[known],updated[name][:n][known],updated["actual"][:n][known])
                  for name in ("shuffled","mean")}
    table.update(vs_champion=vs_champ,actual_vs_controls=vs_control,
                 eligible=all(v["net"]>0 for v in (vs_champ["actual"],*vs_control.values())))
    (REPORT/"results.json").write_text(json.dumps(table,indent=2)+"\n")
    print(table["eligible"],{k:v["net"] for k,v in vs_champ.items()},{k:v["net"] for k,v in vs_control.items()})
    if table["eligible"]:
        freeze(ids[n:],updated["actual"][n:],table)


def freeze(ids, score, table):
    art,doc = ART/("proposal_"+VERSION),ROOT/"reports"/("proposal_"+VERSION)
    for d in (art,doc):
        d.mkdir(exist_ok=True)
    packet = art/"prediction_packet.npz"
    with np.load(OUT/"full.npz") as f:
        np.testing.assert_array_equal(ids,f["ids"])
        if not packet.is_file():
            np.savez_compressed(packet,ids=ids,parent=f["parent"],ca_delta=f["ca_delta"],ti_delta=f["ti_delta"],
                                ca_support=f["ca_support"],ti_support=f["ti_support"],
                                ca_region=f["ca_region"],ti_region=f["ti_region"])
    with np.load(packet) as z:
        np.testing.assert_array_equal(ids,z["ids"])
        ca,ti=z["ca_delta"],z["ti_delta"]
        amount=np.where(ca*ti>0,np.sign(ti)*np.minimum(np.abs(ti),np.abs(ca)),0.)
        intersections=np.array([[len(set(a)&set(b)) for b in z["ti_support"]] for a in z["ca_support"]])
        values=intersections[z["ca_region"],z["ti_region"]]
        restored=attenuate(z["parent"],amount,values/(4096-values))
    np.testing.assert_array_equal(restored,score)
    csv=art/"submission.csv"
    pd.DataFrame(dict(PassengerId=ids,Transported=score>=.5)).to_csv(csv,index=False)
    pd.DataFrame(dict(PassengerId=ids,probability=score,reload_probability=restored)).to_csv(art/"test_probabilities.csv",index=False)
    check=validate_submission(csv,ROOT/"data/official/test.csv")
    duplicates=[p.name for p in (ROOT/"reports").glob("*/online_attempts/*.json")
                if json.loads(p.read_text()).get("file_sha256")==check["sha256"]]
    if duplicates:
        raise ValueError(f"Duplicate export {duplicates}")
    manifest=dict(**check,version=VERSION,training_rows=8693,parent_submission_ref=59326492,
                  model_sha256=sha256(packet),reload_difference=0,changed=table["folds"]["full"]["test_changes"]["actual"])
    for d in (art,doc):
        for name,data in (("manifest",manifest),("selection",dict(version=VERSION,**table))):
            (d/f"{name}.json").write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    main()
