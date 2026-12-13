"""Challenge fixed corrections under a new, label-free partition of orders.

The reference is a cheaper retrained ensemble, not a replay of the leaderboard
entry. Each label was previously used for development in other partitions.
"""

import gc
import json
from pathlib import Path
import resource
from time import monotonic

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.bills_d14.run import table, combine, study
from experiments.lightpfn_d02.run import load_manifest
from experiments.local_d14.evaluate import compare, odds
from experiments.receipt_index_directions_d05.run import FEES
from experiments.zone_d14.run import graph, fit
from experiments.zone_d14.random_effect import integrated
from kaggle_workflow import sha256

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/replication_d14"
REPORT = ROOT / "reports/local_d14/replication.json"
SEED = 20261214


def split(g, n):
    orders, inv = np.unique(g[:n], return_inverse=True)
    order_fold = np.random.default_rng(SEED).permutation(len(orders)) % 4
    return order_fold[inv]


def forecast(frame, y, g, t, q, seed):
    from experiments.tabicl_row_representation_d03.run import estimator
    from experiments.causilo_cluster_context_d02.run import CausiloClassifier, RELEASE
    from experiments.catboost_single_missing_d03.run import CATEGORIES, fit as tree

    def prob(m, x):
        return np.concatenate(
            [m.predict_proba(x.iloc[r])[:, 1] for r in np.array_split(q, (len(q) + 127) // 128)]
        )

    x = frame.copy()
    for c in CATEGORIES:
        x[c] = x[c].fillna("?").astype(str)
    raw = prob(tree(x, y, t), x)
    totals = x[FEES].fillna(0).sum(1)
    x["OtherPaid"] = totals.groupby(g).transform("sum") - totals
    x["OtherNonzero"] = (totals > 0).groupby(g).transform("sum") - (totals > 0).astype(int)
    x["PartyAge"] = x.Age.groupby(g).transform("mean")
    x["Order"] = g
    party = prob(tree(x, y, t), x)
    x = frame.copy()
    for c in CATEGORIES:
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    support = np.sort(np.random.default_rng(seed).choice(t, 2048, replace=False))
    tab = estimator(4, False)
    tab.fit(x.iloc[support], y[support])
    tab_p = np.concatenate([tab.predict_proba(x.iloc[r])[:, 1] for r in np.array_split(q, 5)])
    del tab
    gc.collect()
    print("two trees and TabICL done", flush=True)
    causal = CausiloClassifier(
        checkpoint_path=RELEASE / "model.safetensors",
        device="cpu",
        random_state=441,
        n_estimators=4,
        max_context=2048,
        use_kv_cache=True,
    )
    causal.fit(frame.iloc[t], y[t])
    causal_p = prob(causal, frame)
    predictions = np.array([raw, party, tab_p, causal_p], dtype=float)
    assert np.isfinite(predictions).all()
    return predictions


def run():
    OUT.mkdir(exist_ok=True)
    x, y, g, ids = load_manifest()
    n = len(y)
    partition = split(g, n)
    models, eligible, gates = graph(ids, g, 0.5)
    bill_gates = dict(
        pay=x[FEES].sum(axis=1).to_numpy() > 0, earth=x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool)
    )
    bill_gates["zero"] = ~bill_gates["pay"]
    X = table(ids)
    methods = ["bills", "shared", "long", "joint", "independent"]
    base = np.full(n, np.nan)
    d = {k: np.zeros(n) for k in methods}
    for k in range(4):
        t, q = np.flatnonzero(partition != k), np.flatnonzero(partition == k)
        assert not np.intersect1d(g[t], g[q]).size
        file = OUT / f"fold{k}.npz"
        if not file.exists():
            start = monotonic()
            pred = forecast(x, y, g, t, q, SEED + k)
            _, arms = study((t, q), X, (ids, g, y, bill_gates))
            arms = combine(arms)
            bills = 0.6 * (arms["censor_pay"] + arms["retail_both"])
            np.savez_compressed(file, ids=ids[q], t=t, q=q, pred=pred, bills=bills)
            print(
                "fold",
                k,
                len(q),
                round(monotonic() - start, 1),
                "s",
                round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20),
                "MiB",
                flush=True,
            )
            gc.collect()
        with np.load(file) as z:
            for key, v in dict(ids=ids[q], t=t, q=q).items():
                np.testing.assert_array_equal(z[key], v)
            base[q] = expit(odds(z["pred"]).mean(0))
            d["bills"][q] = z["bills"]
        for field, ratio in (("shared", 0.75), ("long", 1.0)):
            (design, prior), population = models[field + "_field"]
            b = q[gates["party"][q]]
            raw = fit(design, prior, t[population[t]], b, y)
            d[field][b] = ratio * (raw - odds(base[b]))
        (design, prior), population = models["shared_field"]
        for key in ("joint", "independent"):
            marginal = integrated(design, prior, g, t[population[t]], b, y, eligible, key == "independent")
            d[key][b] = 0.75 * (marginal - odds(base[b]))
    assert np.isfinite(base).all()
    for field in ("long", "joint"):
        assert not np.any(d["bills"] * d[field])
    d["bills_joint"] = d["bills"] + d["joint"]
    summary = dict(
        seed=SEED,
        rows=n,
        bookings=len(np.unique(g[:n])),
        split="Four folds by permuted unique booking number without labels. Labels reused in past development.",
        reference="Equal log odds of raw CatBoost, party CatBoost, TabICL and Causilo. Different from 59789584.",
        baseline_correct=int(((base >= 0.5) == y).sum()),
        screened_against="Bills and two original G-deck variants fixed before retraining. Integrated joint and independent controls added while fitting, before viewing the new scores.",
        party_target=int(gates["party"][:n].sum()),
        fitted_predictions={p.name: sha256(p) for p in sorted(OUT.glob("fold*.npz"))},
        results={},
    )
    for name, delta in d.items():
        r = compare(y, base, delta, np.arange(n))
        r["fold_net"] = [compare(y, base, delta, np.flatnonzero(partition == k))["net"] for k in range(4)]
        assert sum(r["fold_net"]) == r["net"]
        summary["results"][name] = r
    print(summary)
    REPORT.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    import torch

    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    with threadpool_limits(3):
        run()
