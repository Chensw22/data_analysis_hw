"""Predict a continuous, invertible spending balance conditional on passenger outcome."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_binary_regression_d02.evaluate import (
    ART, CausiloClassifier, CausiloRegressor, DESIGN, SEED, SIZE, SOURCE, load_cluster,
    load_manifest, metrics, odds,
)

OUT = ART / "causilo_bill_factor_d02"
REPORT = ROOT / "reports/causilo_bill_factor_d02"
PERSONAL = ["RoomService", "Spa", "VRDeck"]
RETAIL = ["FoodCourt", "ShoppingMall"]
HALF_WIDTH = .25
PSEUDOCOUNT = 1.0


def factor_table(x):
    names = PERSONAL + RETAIL
    bills = x[names]
    personal = bills[PERSONAL].sum(axis=1,min_count=3)
    retail = bills[RETAIL].sum(axis=1,min_count=2)
    eligible = ((personal > 0) & (retail > 0)).to_numpy()
    total = (personal + retail).to_numpy()[eligible]
    b = np.full(len(x), np.nan)
    b[eligible] = np.log((personal[eligible]/retail[eligible]).to_numpy())
    table = x.drop(columns=names).copy()
    table["RoomServiceShare"] = bills.RoomService / personal.where(personal > 0)
    table["SpaShare"] = bills.Spa / personal.where(personal > 0)
    table["FoodCourtShare"] = bills.FoodCourt / retail.where(retail > 0)
    np.testing.assert_array_equal(total,table.TotalPaid.to_numpy()[eligible])
    shares = table.loc[eligible,["RoomServiceShare","SpaShare","FoodCourtShare"]].to_numpy()
    p = total * expit(b[eligible])
    r = total - p
    rebuilt = np.column_stack([p*shares[:,0],p*shares[:,1],p*(1-shares[:,0]-shares[:,1]),
                               r*shares[:,2],r*(1-shares[:,2])])
    original = bills.loc[eligible,names].to_numpy()
    np.testing.assert_allclose(rebuilt,original,rtol=0,atol=1e-8)
    return table,b,eligible,float(np.max(np.abs(rebuilt-original)))


def fit_predict(model_type, table, label, support, query, device, query_balance=None):
    regression = model_type is CausiloRegressor
    weights = ART/"causilo_regression_d02" if regression else SOURCE
    model = model_type(mode="light",max_context=SIZE,random_state=SEED,device=device,use_kv_cache=True,
                       checkpoint_path=weights/"model.safetensors")
    model.fit(table.iloc[support], label[support])
    blocks = []
    for chunk in np.array_split(query,(len(query)+95)//96):
        frame = table.iloc[chunk]
        if not regression:
            blocks.append(model.predict_proba(frame)[:,1])
            continue
        both = []
        observed = query_balance[chunk,None]
        for value in (0,1):
            guessed = frame.assign(HypothesizedOutcome=value)
            quant = model.predict(guessed,output_type="raw")
            assert quant.shape == (len(chunk),999) and np.isfinite(quant).all()
            assert (np.diff(quant,axis=1)>=0).all()
            count = (np.abs(quant-observed)<=HALF_WIDTH).sum(axis=1)
            # Beta(1,1) smoothing: one pseudo-vote for each outcome inside/outside the interval.
            mass = (count + PSEUDOCOUNT) / (quant.shape[1] + 2*PSEUDOCOUNT)
            both.append(np.column_stack([mass,quant[:,99],quant[:,499],quant[:,899]]))
        blocks.append(np.stack(both,axis=1))
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return np.concatenate(blocks)


def run(folds,device):
    torch.set_num_threads(2)
    x,y,g,ids = load_manifest()
    ref_ids,ref_y,champ,known,_ = load_cluster()
    np.testing.assert_array_equal(ref_ids,ids)
    np.testing.assert_array_equal(ref_y,y)
    table,b,eligible,max_error = factor_table(x)
    n = len(y)
    # Create label-bearing data only for regression support. Every query explicitly overwrites the field.
    hypoth = np.full(len(x),np.nan)
    with np.load(DESIGN/"design.npz") as z:
        fold,reserved = z["folds"][0,:n],z["reserved"][:n]
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    path = REPORT/"results.json"
    report = json.loads(path.read_text()) if path.exists() else dict(
        reference=59258194, folds={}, original_fields=table.columns.tolist(), training_total=n,
        eligible_train=int(eligible[:n].sum()), eligible_known=int((eligible[:n]&known).sum()),
        eligible_test=int(eligible[n:].sum()),test_total=len(eligible)-n,max_reconstruction_error=max_error,
        interval_half_width=HALF_WIDTH,mass_smoothing=PSEUDOCOUNT,
        method="Use 999 target quantiles under both hypothetical outcome values; add one pseudocount "
               "inside and one outside the interval; update the categorical prior by their likelihood ratio.")
    for k in folds:
        train = np.flatnonzero(eligible[:n] & ~reserved & (fold!=k))
        population = np.flatnonzero(known & (fold==k))
        q = population[eligible[population]]
        support = np.sort(np.random.default_rng(SEED+k).choice(train,SIZE,replace=False))
        assert not np.intersect1d(g[support],g[population]).size
        cache = OUT/f"fold{k}.npz"
        if cache.is_file():
            with np.load(cache) as z:
                np.testing.assert_array_equal(z["ids"],ids[q])
                np.testing.assert_array_equal(z["support"],ids[support])
                prior,direct,conditional = z["prior"],z["direct"],z["conditional"]
        else:
            prior = fit_predict(CausiloClassifier,table,y,support,q,device)
            direct = fit_predict(CausiloClassifier,table.assign(Balance=b),y,support,q,device)
            hypoth[:] = np.nan
            hypoth[support] = y[support]
            conditional = fit_predict(CausiloRegressor,table.assign(HypothesizedOutcome=hypoth),b,support,q,device,b)
            np.savez_compressed(cache,ids=ids[q],support=ids[support],prior=prior,direct=direct,conditional=conditional)
        mass = conditional[:,:,0]
        ratio = np.log(mass[:,1]/mass[:,0])
        posterior = expit(odds(prior)+ratio)
        adjustment = expit(odds(champ[q])+.5*(odds(posterior)-odds(direct)))
        actual = conditional[np.arange(len(q)),y[q]]
        counter = conditional[np.arange(len(q)),1-y[q]]
        overall = champ[population].copy()
        overall[eligible[population]] = adjustment
        s = dict(evaluated=len(population),covered=len(q),support_counts=np.bincount(y[support]).tolist(),
                 outcomes=np.bincount(y[q]).tolist(),median_absolute_balance_error=float(np.median(abs(actual[:,2]-b[q]))),
                 mean_absolute_balance_error=float(mean_absolute_error(b[q],actual[:,2])),
                 conditional_80pct_coverage=float(np.mean((actual[:,1]<=b[q])&(b[q]<=actual[:,3]))),
                 observed_interval_mass_true_class_mean=float(actual[:,0].mean()),
                 observed_interval_mass_counterfactual_mean=float(counter[:,0].mean()),
                 prior=metrics(y[q],prior,direct),direct=metrics(y[q],direct,direct),
                 bayes=metrics(y[q],posterior,direct),champion=metrics(y[q],champ[q],champ[q]),
                 transfer_eligible=metrics(y[q],adjustment,champ[q]),
                 transfer_all=metrics(y[population],overall,champ[population]))
        report["folds"][str(k)]=s
        path.write_text(json.dumps(report,indent=2)+"\n")
        print(k,len(q),len(population),"direct",s["direct"]["correct"],"bayes",s["bayes"]["correct"],
              "champion change",s["transfer_eligible"]["net"],flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folds",nargs="*",type=int,default=[4,0])
    parser.add_argument("--device",choices=["mps","cpu"],default="mps")
    args = parser.parse_args()
    run(args.folds,args.device)
