"""Compare the actual booking sequence with an order-level permutation on the same manifest."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import expit, logit

from run import DESIGN, ROOT, load_manifest, model_factory

sys.path.insert(0, str(ROOT))
from scored_causilo_incumbent import load as load_incumbent

OUT = ROOT / "artifacts/causilo_cabin_order_d02"
REPORT = ROOT / "reports/causilo_cabin_order_d02"
PERMUTATION_SEED = 721441
NEIGHBORS = 64


def order_features(base, groups, ranks):
    """Fit a local linear trend across distinct other bookings within each deck and side."""
    frame = base[["Deck", "Side", "CabinNumber"]].copy()
    frame["booking"] = groups
    frame["rank"] = ranks
    cells = frame.dropna().groupby(["Deck", "Side", "booking"],sort=True).agg(
        cabin=("CabinNumber","median"), rank=("rank","first")).reset_index()
    cells["difference"] = np.nan
    for _, lane in cells.groupby(["Deck", "Side"], sort=False):
        lane = lane.sort_values("rank")
        if len(lane) < 3:
            continue
        r = lane["rank"].to_numpy()
        c = lane.cabin.to_numpy()
        expected = np.empty(len(lane))
        for i in range(len(lane)):
            subset = np.arange(max(0,i-NEIGHBORS), min(len(lane),i+NEIGHBORS+1))
            others = subset[subset!=i]
            dist = r[others]-r[i]
            keep = np.argsort(abs(dist), kind="stable")[:NEIGHBORS]
            dx = dist[keep]
            values = c[others[keep]]
            # At the most distant of the chosen orders the Gaussian weight is exp(-2).
            w = np.exp(-2*(dx/np.max(abs(dx)))**2)
            xbar = np.average(dx,weights=w)
            ybar = np.average(values,weights=w)
            slope = np.sum(w*(dx-xbar)*(values-ybar))/np.sum(w*(dx-xbar)**2)
            expected[i] = ybar-slope*xbar
        cells.loc[lane.index,"difference"] = c-expected
    difference = frame.merge(cells[["Deck", "Side","booking","difference"]], on=["Deck","Side","booking"],
                             how="left", sort=False, validate="many_to_one").difference
    return base.assign(BookingPercentile=ranks, BookingCabinTrendDeviation=difference)


def summary(score, incumbent, y, mask):
    new = (score[mask] >= .5) == y[mask]
    old = (incumbent[mask] >= .5) == y[mask]
    return dict(rows=len(new), correct=int(new.sum()), accuracy=float(new.mean()),
                repairs=int((new&~old).sum()), damage=int((old&~new).sum()))


def run(all_folds):
    torch.set_num_threads(3)
    base,y,groups,ids = load_manifest()
    order, index = np.unique(groups,return_inverse=True)
    relative = (np.arange(len(order))+.5)/len(order)
    real = order_features(base,groups,relative[index])
    placebo = order_features(base,groups,np.random.default_rng(PERMUTATION_SEED).permutation(relative)[index])
    assert list(real) == list(placebo) and real.iloc[:,:-2].equals(base)
    np.testing.assert_array_equal(real.iloc[:,-1].isna(),placebo.iloc[:,-1].isna())
    roster, labels, incumbent, known, later = load_incumbent()
    np.testing.assert_array_equal(roster,ids)
    np.testing.assert_array_equal(y,labels)
    factory = model_factory("causilo")
    n = len(y)
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    fingerprint = hashlib.sha256(Path(__file__).read_bytes() + pd.util.hash_pandas_object(real).values.tobytes()
                                 + pd.util.hash_pandas_object(placebo).values.tobytes()).hexdigest()
    scores = {name:np.full(len(ids),np.nan) for name in ("raw","real","placebo")}
    with np.load(DESIGN/"design.npz") as design:
        np.testing.assert_array_equal(ids, design["ids"])
        fold, reserved = design["folds"][0],design["reserved"]
    for k in ([4,0,1,2,3] if all_folds else [4,0]):
        with np.load(ROOT/f"artifacts/causilo_d02/fold{k}.npz") as old:
            t, q = old["train"], np.flatnonzero(fold==k)
            np.testing.assert_array_equal(t,np.flatnonzero((fold[:n]!=k)&~reserved[:n]))
            np.testing.assert_array_equal(old["ids"],ids[q])
            assert not np.intersect1d(groups[t],groups[q]).size
            scores["raw"][q] = old["p"]
        for name, features in (("real", real),("placebo",placebo)):
            fn = OUT/f"{name}_fold{k}.npz"
            if fn.exists():
                with np.load(fn) as z:
                    assert z["fingerprint"].item()==fingerprint
                    np.testing.assert_array_equal(z["train"],t)
                    np.testing.assert_array_equal(z["ids"],ids[q])
                    values=z["p"]
            else:
                model = factory()
                assert model.mode=="light" and model.max_context==2048 and model.random_state==441
                model.fit(features.iloc[t],y[t])
                values=model.predict_proba(features.iloc[q])[:,1]
                tmp=fn.with_suffix(".tmp.npz")
                np.savez_compressed(tmp,ids=ids[q],train=t,p=values,fingerprint=fingerprint)
                tmp.replace(fn)
                print(f"finished {name} fold {k}",flush=True)
            scores[name][q]=values
    evaluated = np.isfinite(scores["real"])
    assert np.array_equal(evaluated,np.isfinite(scores["placebo"]))
    delta = logit(np.clip(scores["real"],1e-7,1-1e-7))-logit(np.clip(scores["placebo"],1e-7,1-1e-7))
    updated = expit(logit(np.clip(incumbent,1e-7,1-1e-7))+.5*delta)
    arms = dict(**scores,incumbent=incumbent,half_log_odds=updated)
    populations = {"known":known,"later":later,"early_known":known&~later}
    result = {"split":"complete" if all_folds else "screen_4_0","incumbent_submission":"59254610",
              "order_count":len(order),"observed_deviation_rows":int(real.BookingCabinTrendDeviation.notna().sum()),
              "permutation_seed":PERMUTATION_SEED,"other_booking_neighbors":NEIGHBORS,"fingerprint":fingerprint,"results":{}}
    for part,mask in populations.items():
        select=mask&evaluated[:n]
        result["results"][part]={name:summary(p[:n],incumbent[:n],y,select) for name,p in arms.items()}
        result["results"][part]["real_vs_placebo"]=summary(scores["real"][:n],scores["placebo"][:n],y,select)
    held_test=evaluated[n:]
    original=incumbent[n:][held_test]>=.5
    prediction=updated[n:][held_test]>=.5
    result["split_trained_test"]={"queried":int(held_test.sum()),"changes":int((prediction!=original).sum())}
    stage=result["split"]
    np.savez_compressed(OUT/f"{stage}_aligned.npz",ids=ids,**arms)
    (REPORT/f"{stage}.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-folds",action="store_true")
    run(parser.parse_args().all_folds)
