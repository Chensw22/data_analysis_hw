"""Fit a passenger classifier with the other members' observed booking attributes."""
import json
from collections import defaultdict
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from joint_party_tabicl_n26 import features as booking_features
from scored_context_incumbent import ART, load_four_member

TAG = "causilo_companion_fields_d03"
OUT = ART / TAG
REPORT = ROOT / "reports" / TAG


def donors(frame, groups, include):
    """Keep booking sizes, origins and passenger positions matched, shuffling whole parties."""
    pools = defaultdict(list)
    eligible = np.isin(groups, np.unique(groups[include]))
    for _, sub in frame.loc[eligible].groupby(groups[eligible], sort=True):
        common = sub.HomePlanet.mode()
        pools[(len(sub), common.iloc[0] if len(common) else "")].append(sub.index.to_numpy())
    order = np.arange(len(groups))
    rng = np.random.default_rng(441)
    for records in pools.values():
        if len(records)<2:
            continue
        members = np.stack(records)[rng.permutation(len(records))]
        order[members] = np.roll(members,1,axis=0)
    assert np.isin(groups[order[include]], groups[include]).all()
    return order


def fit_arm(tag, arm, factory, x, y, ids, train, query, source):
    path = OUT / f"{tag}_{arm}.npz"
    if not path.exists():
        model = factory()
        model.fit(x.iloc[train],y[train])
        p = model.predict_proba(x.iloc[query])[:,1].astype(float)
        assert np.isfinite(p).all()
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,train=ids[train],query=ids[query],source=source,p=p)
        temp.replace(path)
    with np.load(path) as z:
        np.testing.assert_array_equal(z["train"],ids[train])
        np.testing.assert_array_equal(z["query"],ids[query])
        np.testing.assert_array_equal(z["source"],source)
        return z["p"]


def main():
    x, y, groups, ids = load_manifest()
    rid, truth, parent, known, later = load_four_member()
    np.testing.assert_array_equal(ids,rid)
    np.testing.assert_array_equal(y,truth)
    n = len(y)
    frame = pd.concat([pd.read_csv(ROOT/f"data/official/{name}.csv",usecols=lambda col: col!="Transported")
                       for name in ("train","test")],ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId,ids)
    paired, sizes = booking_features(frame,groups)
    peer = paired.filter(regex="^other_")
    assert peer.shape[1]==7
    np.testing.assert_array_equal(x.BookingSize,sizes)
    truth_table = pd.concat([x,peer],axis=1)
    with np.load(DESIGN/"design.npz") as design:
        np.testing.assert_array_equal(design["ids"],ids)
        fold,reserved = design["folds"][0,:n],design["reserved"][:n]
    factory = model_factory("causilo_full")
    predicted = parent.copy()
    controls = parent.copy()
    covered = np.zeros(n,bool)
    results = dict(reference=59260190, features=list(peer), folds={}, method="Fit only bookings with at least two passengers using the same global four-member Causilo. Add other passengers' mean age, observed CryoSleep and five mean log1p charges to the focal 15 columns. Compare focal-only and matched-size/origin whole-booking displaced peers. Transfer half the true-minus-focal log odds to the released score for people travelling with others.",
                   pilot="Stop if the two-fold transfer and the true-versus-displaced transfer are both nonpositive. Only proceed to full fit with positive five-fold transfer and improvement over displaced peers.")
    for k in (4,0,1,2,3,"full"):
        if k=="full":
            train = np.flatnonzero(sizes[:n]>1)
            all_query = np.arange(n,len(ids))
        else:
            train = np.flatnonzero((sizes[:n]>1) & ~reserved & (fold!=k))
            all_query = np.flatnonzero(known & (fold==k))
        query = all_query[sizes[all_query]>1]
        assert not np.intersect1d(groups[train],groups[query]).size
        train_donors = donors(frame,groups,train)[train]
        query_donors = donors(frame,groups,query)[query]
        shuffled = peer.copy()
        shuffled.iloc[train] = peer.iloc[train_donors].to_numpy()
        shuffled.iloc[query] = peer.iloc[query_donors].to_numpy()
        displaced = pd.concat([x,shuffled],axis=1)
        people = np.r_[train,query]
        base = fit_arm(k,"focal",factory,x,y,ids,train,query,ids[people])
        native = fit_arm(k,"companions",factory,truth_table,y,ids,train,query,ids[people])
        fake = fit_arm(k,"displaced",factory,displaced,y,ids,train,query,ids[np.r_[train_donors,query_donors]])
        predicted[query] = replay(parent[query],base,native,.5,1e-7)
        controls[query] = replay(parent[query],base,fake,.5,1e-7)
        if k=="full":
            results["test_changes"] = int(((predicted[n:]>=.5)!=(parent[n:]>=.5)).sum())
            results["status"] = "full_fit"
        else:
            covered[all_query]=True
            results["folds"][k] = dict(companions=len(query), train=len(train), displaced=int((query!=query_donors).sum()),
                native=comparison(y[query],base,native),native_against_displaced=comparison(y[query],fake,native),
                transfer=comparison(y[query],parent[query],predicted[query]))
            results["overall"] = comparison(y[covered],parent[:n][covered],predicted[:n][covered])
            results["control"] = comparison(y[covered],controls[:n][covered],predicted[:n][covered])
            results["later"] = comparison(y[later],parent[:n][later],predicted[:n][later])
            if k==3:
                np.testing.assert_array_equal(covered,known)
            if (k==0 and max(results[s]["net"] for s in ("overall","control"))<=0) or (
                    k==3 and min(results[s]["net"] for s in ("overall","control"))<=0):
                results["status"] = "retired"
        (REPORT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        print(k,results["overall"],results["control"],flush=True)
        if results.get("status")=="retired":
            break


if __name__=="__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    with threadpool_limits(2):
        main()
