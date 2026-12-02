"""Estimate Bernoulli probabilities from the native Causilo regression quantiles."""
import argparse
import gc
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import DESIGN, load_manifest
from scored_context_incumbent import load_cluster

ART = ROOT / "artifacts"
SOURCE = ART / "causilo_d02"
sys.path.insert(0, str(SOURCE / "packages"))
from causilo import CausiloClassifier, CausiloRegressor

OUT = ART / "causilo_binary_regression_d02"
REPORT = ROOT / "reports/causilo_binary_regression_d02"
SEED = 441
SIZE = 2048
METHODS = ("classifier", "mean", "mass")


def odds(p):
    return logit(np.clip(p, .001, .999))


def split(groups, eligible, query, seed):
    rng = np.random.default_rng(seed)
    booking = rng.permutation(np.unique(groups[eligible]))
    smallest = np.searchsorted(np.cumsum([np.sum(groups[eligible] == g) for g in booking]), 1000)
    calibration = eligible[np.isin(groups[eligible], booking[:smallest + 1])]
    pool = np.setdiff1d(eligible, calibration)
    support = np.sort(rng.choice(pool, SIZE, replace=False))
    for a, b in [(calibration, query), (support, query), (support, calibration)]:
        assert not np.intersect1d(groups[a], groups[b]).size
    return support, calibration


def scores(x, y, support, evaluate, mode, device):
    settings = dict(mode="light", max_context=SIZE, random_state=SEED, device=device, use_kv_cache=True)
    if mode == "classifier":
        model = CausiloClassifier(checkpoint_path=SOURCE / "model.safetensors", **settings)
    else:
        model = CausiloRegressor(checkpoint_path=ART / "causilo_regression_d02/model.safetensors", **settings)
    model.fit(x.iloc[support], y[support])
    estimates = []
    for chunk in np.array_split(evaluate, (len(evaluate) + 95) // 96):
        if mode == "classifier":
            estimates.append(model.predict_proba(x.iloc[chunk])[:, 1:2])
        else:
            quantiles = model.predict(x.iloc[chunk], output_type="raw")
            assert quantiles.shape == (len(chunk), 999) and np.isfinite(quantiles).all()
            assert (np.diff(quantiles, axis=1) >= 0).all()
            mean = quantiles.mean(1)
            mass = (quantiles > .5).mean(1)
            estimates.append(np.column_stack([mean, mass]))
            if len(estimates) == 1:
                # Single-member mean is the average native quantile in the package.
                native_mean = model.predict(x.iloc[chunk[:3]], output_type="mean")
                np.testing.assert_allclose(mean[:3], native_mean, atol=2e-5, rtol=0)
    del model
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return np.concatenate(estimates)


def calibrate(a, n, y):
    model = LogisticRegression(C=1e6, max_iter=500).fit(odds(a[:n])[:, None], y)
    return model.predict_proba(odds(a[n:])[:, None])[:, 1], [float(model.coef_[0,0]), float(model.intercept_[0])]


def metrics(y, p, ref):
    good = (p >= .5) == y
    was_good = (ref >= .5) == y
    safe = np.clip(p, 1e-7, 1-1e-7)
    return dict(n=len(y), correct=int(good.sum()), accuracy=float(good.mean()),
                auc=float(roc_auc_score(y,p)), log_loss=float(log_loss(y,safe)),
                brier=float(brier_score_loss(y,safe)), fixed=int((good & ~was_good).sum()),
                harmed=int((~good & was_good).sum()), net=int(good.sum()-was_good.sum()))


def run(which, device):
    torch.set_num_threads(2)
    x,y,g,ids = load_manifest()
    ref_ids,ref_y,parent,known,_ = load_cluster()
    np.testing.assert_array_equal(ids, ref_ids)
    np.testing.assert_array_equal(y, ref_y)
    assert x.shape[1] == 15
    with np.load(DESIGN/"design.npz") as design:
        fold = design["folds"][0,:len(y)]
        reserved = design["reserved"][:len(y)]
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    report_path = REPORT/"results.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {
        "reference":59258194, "folds":{}, "method":
        "Identical 2,048 support passengers and feature table for single-member classification and regression. "
        "Early, fold-specific calibration orders are disjoint from both support and validation. "
        "The mean and the fraction above 0.5 are reduced from all 999 native ordered quantiles. "
        "Fit separate Platt transforms on support-disjoint calibration rows for all three scores. "
        "Champion transfer is +0.5*(calibrated regression logit - calibrated ordinary classifier logit)."}
    total = {m: [] for m in ("target","group","parent",*METHODS,*(f"calibrated_{m}" for m in METHODS), "delta_mean", "delta_mass")}
    for k in which:
        q = np.flatnonzero(known & (fold == k))
        t = np.flatnonzero(~reserved & (fold != k))
        support, cal = split(g, t, q, SEED+k)
        query = np.r_[cal,q]
        cache = OUT / f"fold{k}.npz"
        if cache.exists():
            with np.load(cache) as z:
                np.testing.assert_array_equal(ids[query], z["ids"])
                np.testing.assert_array_equal(ids[support], z["support_ids"])
                raw = z["raw"]
        else:
            classifier = scores(x,y,support,query,"classifier",device)
            print(f"fold {k} classifier completed", flush=True)
            regression = scores(x,y,support,query,"regression",device)
            raw = np.column_stack([classifier, regression])
            np.savez_compressed(cache, ids=ids[query], support_ids=ids[support], calibration=len(cal), raw=raw)
        n = len(cal)
        calibrated, platt = {}, {}
        for j, m in enumerate(METHODS):
            calibrated[m], platt[m] = calibrate(raw[:,j],n,y[cal])
        report["folds"][str(k)] = stats = dict(
            support=len(support), calibration=n, query=len(q), support_orders=int(len(np.unique(g[support]))),
            calibration_orders=int(len(np.unique(g[cal]))), platt=platt,
            regression_mean_range=[float(raw[:,1].min()),float(raw[:,1].max())],
            mass_unique=int(np.unique(raw[:,2]).size), scores={}, calibrated={}, transfer={},
            parent=metrics(y[q],parent[q],parent[q]))
        for name, values in [("target", y[q]), ("group", g[q]), ("parent",parent[q])]:
            total[name].append(values)
        for j, m in enumerate(METHODS):
            total[m].append(raw[n:,j])
            total[f"calibrated_{m}"].append(calibrated[m])
            stats["scores"][m] = metrics(y[q],raw[n:,j],raw[n:,0])
            stats["calibrated"][m] = metrics(y[q],calibrated[m],calibrated["classifier"])
            if m != "classifier":
                p = expit(odds(parent[q])+.5*(odds(calibrated[m])-odds(calibrated["classifier"])))
                stats["transfer"][m] = metrics(y[q],p,parent[q])
                total[f"delta_{m}"].append(p)
        report_path.write_text(json.dumps(report,indent=2)+"\n")
        print(k,"parent",stats["parent"]["correct"],"calibrated",
              [(m,stats["calibrated"][m]["correct"]) for m in METHODS],
              "transfer",{m:z["net"] for m,z in stats["transfer"].items()},flush=True)

    if set(which) == set(range(5)):
        a = {m:np.concatenate(v) for m,v in total.items()}
        combined = {}
        for m in ("parent", *METHODS, *(f"calibrated_{m}" for m in METHODS), "delta_mean", "delta_mass"):
            ref = "parent" if m.startswith("delta") or m == "parent" else (
                "calibrated_classifier" if m.startswith("calibrated") else "classifier")
            combined[m] = metrics(a["target"], a[m], a[ref])
        for m in ("delta_mean","delta_mass"):
            dif = ((a[m] >= .5) == a["target"]).astype(int) - ((a["parent"] >= .5) == a["target"]).astype(int)
            _, group_index = np.unique(a["group"], return_inverse=True)
            effect = np.bincount(group_index,weights=dif)
            support, count = np.unique(effect,return_counts=True)
            rng = np.random.default_rng(SEED)
            simulations = rng.multinomial(len(effect),count/count.sum(),size=10000) @ support
            combined[m]["group_bootstrap_net_correct_95pct"] = np.quantile(simulations,[.025,.975]).tolist()
        report["all_folds"] = combined
        report_path.write_text(json.dumps(report,indent=2)+"\n")

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("folds",nargs="*",type=int,default=[4,0])
    parser.add_argument("--device",choices=["mps","cpu"],default="mps")
    args=parser.parse_args()
    run(args.folds,args.device)
