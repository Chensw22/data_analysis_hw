"""Test smooth receipt-composition effects inside posterior probit tree leaves."""

from importlib.metadata import version
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import ndtr
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bayesian_manifest_forest_n23 import BARTModel, BILLS, OutcomeModel, design
from exaone_validation_data import compact_features
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_label_sensitive

OUT = ART / "bart_receipt_slope_d04"
REPORT = ROOT / "reports" / OUT.name
ARMS = ("constant", "receipt_slope", "displaced_slope")
KEPT = 32
SEED = 441


def data(ids):
    fields = ["PassengerId", "HomePlanet", "CryoSleep", "Destination", "VIP", "Age", "Cabin", *BILLS]
    raw = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=fields) for s in ("train", "test")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    group = raw.PassengerId.str[:4]
    size = group.map(group.value_counts()).to_numpy()
    personal = raw[["RoomService", "Spa", "VRDeck"]].sum(axis=1, min_count=3)
    retail = raw[["ShoppingMall", "FoodCourt"]].sum(axis=1, min_count=2)
    mixed = ((personal > 0) & (retail > 0)).to_numpy()
    ratio = (np.log1p(retail) - np.log1p(personal)).to_numpy()
    total = (retail + personal).to_numpy()
    return compact_features(raw), group.to_numpy(str), size, mixed, ratio, total


def displaced(values, home, totals, boundaries, rows):
    # Reallocate only within this training or query set. Keep total expenditure and origin close.
    cells = pd.DataFrame(dict(planet=home[rows], amount=np.searchsorted(boundaries, totals[rows])))
    rng = np.random.default_rng(SEED)
    order = np.arange(len(rows))
    for members in cells.groupby(["planet", "amount"]).indices.values():
        picks = rng.permutation(members)
        order[picks] = np.roll(picks, 1)
    np.testing.assert_array_equal(np.sort(order), np.arange(len(order)))
    return values[rows[order]]


def sample(x, y, t, q, train_basis, query_basis, seed):
    model = BARTModel()
    model.sample(
        X_train=x[t],
        y_train=y[t].astype(float),
        leaf_basis_train=train_basis,
        num_gfr=6,
        num_burnin=24,
        num_mcmc=KEPT,
        general_params=dict(
            outcome_model=OutcomeModel(outcome="binary", link="probit"),
            random_seed=seed,
            num_threads=1,
            num_chains=2,
            keep_gfr=False,
            sample_sigma2_global=False,
        ),
        mean_forest_params=dict(num_trees=48, sample_sigma2_leaf=False),
    )
    draws = ndtr(
        model.predict(X=x[q], leaf_basis=query_basis, terms="mean_forest", type="posterior", scale="linear")
    )
    assert draws.shape == (len(q), 2 * KEPT) and np.isfinite(draws).all()
    return draws.reshape(len(q), 2, KEPT).mean(axis=2)


def forecast(tag, roster, y, train, query, data_values, seed):
    frame, groups, size, eligible, ratio, total = data_values
    t, q = train[eligible[train]], query[eligible[query]]
    assert not set(groups[t]).intersection(groups[q])
    x = design(frame, t, size)
    mu, sd = ratio[t].mean(), ratio[t].std()
    normalized = np.clip((ratio - mu) / sd, -3, 3)
    x = np.column_stack([x, np.nan_to_num(normalized)])
    cuts = np.quantile(total[t], [0.25, 0.5, 0.75])
    home = frame.HomePlanet.to_numpy()

    def bases(rows):
        return (
            None,
            np.column_stack([np.ones(len(rows)), normalized[rows]]),
            np.column_stack([np.ones(len(rows)), displaced(normalized, home, total, cuts, rows)]),
        )

    probabilities = []
    for name, train_basis, query_basis in zip(ARMS, bases(t), bases(q)):
        path = OUT / f"{tag}_{name}_{seed}.npz"
        if not path.exists():
            chains = sample(x, y, t, q, train_basis, query_basis, seed)
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                temp,
                train=roster[t],
                query=roster[q],
                p=chains,
                seed=seed,
                response=y[t],
                center=mu,
                scale=sd,
            )
            temp.replace(path)
        with np.load(path) as z:
            for key, target in (
                ("train", roster[t]),
                ("query", roster[q]),
                ("response", y[t]),
                ("center", mu),
                ("scale", sd),
                ("seed", seed),
            ):
                np.testing.assert_array_equal(z[key], target)
            probabilities.append(z["p"])
    result = np.full((3, len(query), 2), 0.5)
    result[:, eligible[query], :] = np.stack(probabilities)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_label_sensitive()
    n = len(y)
    payload = data(ids)
    eligible = payload[3]
    plans = ART / "dec02_three_action_repair_policy/design.npz"
    with np.load(plans) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["y"], y)
        folds, held = z["folds"][0, :n], z["reserved"][:n]
    assert version("stochtree") == "0.4.5"
    report = dict(
        reference=59334900,
        folds={},
        eligible_test=int(eligible[n:].sum()),
        stochtree_version=version("stochtree"),
        design_sha256=sha256(plans),
        upstream="https://stochtree.ai/about/bart.html",
        sampler=dict(trees=48, chains=2, grow_from_root=6, burn_in=24, retained_per_chain=KEPT, seed=SEED),
        method="Complete, positive retail and personal spending only. The split features always include both service blocks and their standardized log ratio. Compare probit BART with constant leaves to local intercept-and-slope leaves in this ratio, and to equally large leaves with slopes for ratios displaced within origin and fold-training total-spend quartiles. Transfer half the physical-versus-constant log-odds difference to the scored incumbent. Integrate both posterior chains before transfer.",
        gate="Stop at the two-fold pilot if neither native nor transferred accuracy beats the constant-leaf comparator and the transfer fails to beat displacement. For export require positive native, incumbent, and displacement five-fold gains, nonnegative late transfer or three positive folds, and a nonnegative transferred net using each posterior chain separately.",
    )
    oof = np.full((6, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        t = np.arange(n) if k == "full" else np.flatnonzero(~held & (folds != k))
        q = np.arange(n, len(ids)) if k == "full" else np.flatnonzero(known & (folds == k))
        tag = "full" if k == "full" else f"fold{k}"
        parts = forecast(tag, ids, y, t, q, payload, SEED)
        old, real, random = parts.mean(axis=2)
        corrected = replay(best[q], old, real, 0.5, 1.0e-7)
        control = replay(best[q], old, random, 0.5, 1.0e-7)
        if k == "full":
            report["changed_on_test"] = int(((corrected >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(ids[q], best[q], old, real, corrected, report, version="rank_first_bart_receipt_slopes")
            return
        oof[:, q] = [
            corrected,
            control,
            old,
            real,
            *[replay(best[q], parts[0, :, j], parts[1, :, j], 0.5, 1.0e-7) for j in range(2)],
        ]
        m = np.isfinite(oof[0])
        s = m & eligible[:n]
        report["folds"][k] = dict(mixed=int(eligible[q].sum()), delta=comparison(y[q], best[q], corrected))
        report["native"] = comparison(y[s], oof[2, s], oof[3, s])
        report["all"] = comparison(y[m], best[:n][m], oof[0, m])
        report["displaced"] = comparison(y[m], oof[1, m], oof[0, m])
        report["later"] = comparison(y[later], best[:n][later], oof[0, later])
        report["chain_net"] = [comparison(y[m], best[:n][m], oof[j, m])["net"] for j in (4, 5)]
        gains = [report[s]["net"] for s in ("native", "all", "displaced")]
        retire = k == 0 and max(gains) <= 0
        if k == 3:
            np.testing.assert_array_equal(m, known)
            positive = sum(v["delta"]["net"] > 0 for v in report["folds"].values())
            retire = (
                min(gains) <= 0
                or min(report["chain_net"]) < 0
                or (positive < 3 and report["later"]["net"] < 0)
            )
        report["status"] = "retired" if retire else ("eligible" if k == 3 else "running")
        (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
        print(tag, gains, report["chain_net"], report["status"], flush=True)
        if retire:
            return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
