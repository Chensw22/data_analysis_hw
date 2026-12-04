"""Match spending-use flags exactly and isolate how zero service amounts are encoded."""
import json
from pathlib import Path
import sys

import numpy as np
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_row_representation_d03.run import estimator
from scored_context_incumbent import ART, load_crossed_region

NAME = "tabicl_service_hurdles_d04"
OUT = ART/NAME
REPORT = ROOT/"reports"/NAME
PERSONAL = ["RoomService", "Spa", "VRDeck"]
RETAIL = ["FoodCourt", "ShoppingMall"]


def tables(frame):
    control = frame.copy()
    for col in PERSONAL+RETAIL:
        amount = frame[col]
        control[col] = np.log1p(amount)
        control[col+"_state"] = np.select([amount.isna(), amount>0], ["missing","used"], default="unused")
    split = control.copy()
    for col in PERSONAL+RETAIL:
        amount = frame[col]
        split.loc[amount.eq(0), col] = np.nan
        recovered = np.expm1(split[col].to_numpy())
        recovered[split[col+"_state"].eq("unused").to_numpy()] = 0.
        np.testing.assert_allclose(recovered, amount.to_numpy(), equal_nan=True, rtol=1e-11, atol=1e-9)
    return control, split


def main():
    import torch
    torch.set_num_threads(1)
    ids, y, champion, known, late = load_crossed_region()
    n = len(y)
    oof = np.full(n,np.nan)
    paired = np.full((n,2),np.nan)
    report = dict(reference=59326492, method="Both 20-column tables carry the identical five nominal service-use states (missing, unused, used), the identical total, and give positive amounts on the log1p scale. The matched control records an unused service as zero; the hurdle representation omits its numeric amount and preserves the unused category. The two encodings invert to the original five amounts including the missingness pattern. Train four native TabICL members on the original 2048-row ordinary context and transfer half the difference only for passengers with observed positive personal and retail expenses.", gate="Stop at two folds if neither native mixed-spending nor transferred accuracy increases. Require gains in both at five folds before export.",folds={})
    for k in (4,0,1,2,3,"full"):
        x, labels, roster, s, q = read_rows(k)
        np.testing.assert_array_equal(labels,y)
        np.testing.assert_array_equal(roster,ids)
        mask = (x[PERSONAL].gt(0).any(axis=1) & x[RETAIL].gt(0).any(axis=1)).to_numpy()[q]
        path = OUT/f"{k}.npz"
        if not path.exists():
            predictions = []
            for table in tables(x):
                model = estimator(4, False)
                model.fit(table.iloc[s], y[s])
                chunks = [model.predict_proba(table.iloc[part])[:,1].astype(float)
                          for part in np.array_split(q[mask], (mask.sum()+255)//256)]
                predictions.append(np.concatenate(chunks))
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(tmp, ids=ids[q], q=q, mask=mask, support=ids[s], p=predictions)
            tmp.replace(path)
        with np.load(path) as z:
            for key,value in (("ids",ids[q]),("q",q),("mask",mask),("support",ids[s])):
                np.testing.assert_array_equal(z[key],value)
            direct, hurdle = z["p"]
        old, new = (np.full(len(q),.5) for _ in range(2))
        old[mask],new[mask] = direct,hurdle
        score = replay(champion[q],old,new,.5,1e-7)
        if k=="full":
            np.testing.assert_array_equal(q,np.arange(n,len(ids)))
            report["changed_vs_59326492"] = int(((score>=.5)!=(champion[q]>=.5)).sum())
            freeze(ids[q],champion[q],old,new,score,report,version="rank_first_tabicl_positive_amount_hurdle")
            return
        oof[q] = score
        paired[q[mask]] = np.column_stack([direct,hurdle])
        obs = np.isfinite(oof)
        cohort = np.isfinite(paired[:,0])
        report["folds"][k] = dict(native=comparison(y[q[mask]],direct,hurdle),
                                  delta=comparison(y[q[mask]],champion[q[mask]],score[mask]))
        report["native"] = comparison(y[cohort],paired[cohort,0],paired[cohort,1])
        report["all"] = comparison(y[obs],champion[:n][obs],oof[obs])
        report["later"] = comparison(y[late],champion[:n][late],oof[late])
        gains = [report[c]["net"] for c in ("native","all")]
        stop = (k==0 and max(gains)<=0) or (k==3 and min(gains)<=0)
        if k==3:
            np.testing.assert_array_equal(obs,known)
        report["status"] = "retired" if stop else ("eligible" if k==3 else "running")
        (REPORT/"results.json").write_text(json.dumps(report,indent=2)+"\n")
        print(k,gains,report["status"],flush=True)
        if stop:
            return


if __name__=="__main__":
    for folder in (OUT,REPORT):
        folder.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
