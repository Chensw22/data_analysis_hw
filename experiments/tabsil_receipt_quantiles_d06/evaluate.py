"""Read held TabSil bill likelihoods and evaluate prespecified offset-logistic readouts."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/tabsil_receipt_quantiles_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
ARMS = ("histogram", "real", "sham")
BINS, SHRINK, RIDGE = 16, 32., 8.
TREE = dict(SETTINGS, thread_count=1)
FLOOR = 1e-12


def observed_bill(x):
    p = x[["RoomService", "Spa", "VRDeck"]].to_numpy()
    r = x[["FoodCourt", "ShoppingMall"]].to_numpy()
    a, b = p.sum(1), r.sum(1)
    mixed = np.isfinite(a+b) & (a > 0) & (b > 0)
    planet = pd.factorize(x.HomePlanet.fillna("?"), sort=True)[0]
    cluster = (planet*4 + (p > 0).sum(1))*3 + (r > 0).sum(1)
    return mixed, np.log1p(a) - np.log1p(b), cluster


def load_packet(tag, ids, y, mixed, ratio, cluster):
    path = OUT / f"{tag}.npz"
    metadata = json.loads((REPORT / f"{tag}_native.json").read_text())
    digest = sha256(path)
    assert digest == metadata["packet_sha256"]
    t, q = get_rows(tag)
    bookings = ids.astype("U4")
    order = np.random.default_rng(4821).permutation(np.unique(bookings[t]))
    first = np.isin(bookings[t], order[:len(order)//2])
    s, cal = t[first & mixed[t]], t[~first & mixed[t]]
    ask = np.r_[cal, q[mixed[q]]]
    assert not np.intersect1d(bookings[s], bookings[cal]).size
    assert not np.intersect1d(bookings[t], bookings[q]).size
    cuts = np.quantile(ratio[s], np.arange(1, BINS)/BINS)
    bins = np.searchsorted(cuts, ratio[ask])
    train_bins = np.searchsorted(cuts, ratio[s])
    with np.load(path) as z:
        for key, expected in (("q", q), ("t", t), ("s", s), ("cal", cal), ("ask", ask),
                              ("ids", ids[ask]), ("support_labels", y[s]), ("protocol", sha256(PROTOCOL)),
                              ("bins", bins), ("train_bins", train_bins), ("cuts", cuts), ("cluster", cluster)):
            np.testing.assert_array_equal(z[key], expected)
        p = z["outcome_prob"]
    assert p.shape == (2, 2, len(ask), BINS) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    np.testing.assert_allclose(p.sum(-1), 1, atol=2e-10, rtol=0)
    selected = np.take_along_axis(p, bins[None, None, :, None], axis=-1)[..., 0]
    for i in range(2):
        for h in range(2):
            np.testing.assert_array_equal(selected[i, h], p[i, h, np.arange(len(ask)), bins])
    return q, s, cal, ask, bins, train_bins, selected, digest


def histogram(labels, train_bins, train_group, bins, group):
    mass = np.empty((2, len(bins)))
    for h in (0, 1):
        rows = labels == h
        global_counts = .5 + np.bincount(train_bins[rows], minlength=BINS)
        freq = global_counts / global_counts.sum()
        for cell in np.unique(group):
            members = rows & (train_group == cell)
            counts = np.bincount(train_bins[members], minlength=BINS)
            local = (counts + SHRINK*freq) / (members.sum() + SHRINK)
            np.testing.assert_allclose(local.sum(), 1, atol=2e-14, rtol=0)
            lookup = group == cell
            mass[h, lookup] = local[bins[lookup]]
    assert np.all((mass > 0) & (mass <= 1))
    return mass


def calibrate(offset, features, target):
    n = len(target)
    cols = features[:n]
    center, scale = cols.mean(0), cols.std(0)
    scale = np.where(scale < 1e-8, 1., scale)
    matrix = np.column_stack([np.ones(len(offset)), (features-center)/scale])
    fit_x = matrix[:n]
    penalty = np.r_[0., np.full(features.shape[1], RIDGE)]
    def objective(coef):
        logits = offset[:n] + fit_x @ coef
        value = (np.logaddexp(0, logits) - target*logits).sum() + .5 * np.dot(penalty, coef**2)
        gradient = fit_x.T @ (expit(logits)-target) + penalty*coef
        return value, gradient
    opt = minimize(objective, np.zeros(matrix.shape[1]), method="L-BFGS-B", jac=True,
                   options={"ftol": 1e-14, "gtol": 1e-8, "maxiter": 300})
    assert opt.success and np.max(np.abs(opt.jac)) < 1e-3
    p = expit(offset + matrix @ opt.x)
    return p, {"intercept_and_slopes": opt.x.tolist(), "mean": center.tolist(), "scale": scale.tolist(),
               "max_abs_gradient": float(np.abs(opt.jac).max())}


def readout(tag, x, ids, y, anchor, mixed, ratio, cluster):
    q, s, cal, ask, bins, train_bins, tab_mass, source = load_packet(tag, ids, y, mixed, ratio, cluster)
    tree = CatBoostClassifier(**TREE)
    tree.fit(x.iloc[s], y[s], cat_features=[c for c in x if c in CATEGORIES])
    np.testing.assert_array_equal(tree.classes_, [0, 1])
    tree_p = tree.predict_proba(x.iloc[ask], thread_count=1)[:, 1]
    offset = logit(np.clip(tree_p, 1e-7, 1-1e-7))
    hist = histogram(y[s], train_bins, cluster[s], bins, cluster[ask])
    observed_mass = np.concatenate([hist[None], tab_mass])
    log_mass = np.log(observed_mass.clip(FLOOR))
    likelihood_ratio = log_mass[:, 1] - log_mass[:, 0]
    base_features = np.column_stack([offset, likelihood_ratio[0]])
    trained, fits = [], {}
    for a, name in enumerate(ARMS):
        features = base_features if a == 0 else np.column_stack([base_features, likelihood_ratio[a]])
        p, fits[name] = calibrate(offset, features, y[cal])
        trained.append(p)
    native = np.stack(trained)
    assert np.isfinite(native).all()
    eligible = mixed[q]
    local = native[:, len(cal):]
    transferred = np.tile(anchor[q], (3, 1))
    for a in (1, 2):
        transferred[a, eligible] = replay(anchor[q][eligible], local[0], local[a], .25, 1e-7)
    np.testing.assert_array_equal(transferred[:, ~eligible], np.broadcast_to(anchor[q][~eligible], (3, (~eligible).sum())))
    # Save observed-bin masses under each outcome. Held truth enters only the metrics function.
    dest = OUT / f"{tag}_readout.npz"
    temp = dest.with_suffix(".tmp.npz")
    with temp.open("wb") as f:
        np.savez_compressed(f, q=q, s=s, cal=cal, ask=ask, query_ids=ids[q], ids=ids[ask], eligible=eligible,
                            native=native, tree=tree_p, mass=observed_mass, transferred=transferred,
                            arms=ARMS, fits=json.dumps(fits), source=source, protocol=sha256(PROTOCOL))
    temp.replace(dest)
    with np.load(dest) as z:
        for key, data in (("q", q), ("query_ids", ids[q]), ("native", native), ("mass", observed_mass),
                          ("transferred", transferred), ("source", source)):
            np.testing.assert_array_equal(z[key], data)
    return {"q": q, "eligible": eligible, "native": local, "tree": tree_p[len(cal):],
            "mass": observed_mass[:, :, len(cal):], "transferred": transferred,
            "support": len(s), "cal": len(cal), "sha256": sha256(dest), "source": source}


def summary(y, batches):
    q = np.concatenate([v["q"] for v in batches])
    assert len(np.unique(q)) == len(q)
    eligible = np.concatenate([v["eligible"] for v in batches])
    truth, all_truth = y[q][eligible], y[q]
    tree = np.concatenate([v["tree"] for v in batches])
    p = np.concatenate([v["native"] for v in batches], axis=1)
    mass = np.concatenate([v["mass"] for v in batches], axis=2)
    transfer = np.concatenate([v["transferred"] for v in batches], axis=1)
    result = {"rows": len(q), "eligible": len(truth), "eligible_classes": np.bincount(truth,minlength=2).tolist(),
              "histogram_calibration_vs_raw_tree": comparison(truth, tree, p[0]), "arms": {}}
    for i, name in enumerate(ARMS):
        observed = mass[i, truth, np.arange(len(truth))]
        losses = -np.log(observed.clip(FLOOR))
        result["arms"][name] = {
            "bill_nll": float(losses.mean()),
            "bill_nll_by_outcome": [float(losses[truth == h].mean()) for h in (0, 1)],
            "true_observed_bin_probability_below_floor": int((observed < FLOOR).sum()),
            "native_eligible": comparison(truth, p[0], p[i]),
            "transfer_eligible": comparison(truth, transfer[0, eligible], transfer[i, eligible]),
            "transfer_all": comparison(all_truth, transfer[0], transfer[i])}
    return result


def main(tags):
    assert len(set(tags)) == len(tags) and all(tag in {f"fold{i}" for i in range(5)} for tag in tags)
    x, y, _, ids = load_manifest()
    m_ids, m_y, members, known, late = load_members()
    np.testing.assert_array_equal(ids, m_ids)
    np.testing.assert_array_equal(y, m_y)
    assert x.shape[1] == 15
    mixed, ratio, cluster = observed_bill(x)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    anchor = members.mean(axis=0)
    batches = {tag: readout(tag, x, ids, y, anchor, mixed, ratio, cluster) for tag in tags}
    for tag, v in batches.items():
        assert known[v["q"]].all() and np.all(late[v["q"]] == (tag == "fold4"))
    folds = {t: summary(y, [v]) for t, v in batches.items()}
    overall = summary(y, list(batches.values()))
    result = {"tags": tags, "parents": MEMBERS, "protocol_sha256": sha256(PROTOCOL),
              "tree_settings": TREE, "ridge_sum_loss": RIDGE, "histogram_pseudocount_per_bin": .5,
              "cluster_shrink_to_class_global": SHRINK, "bill_log_floor": FLOOR, "weight": .25,
              "native_scope": "Mixed bills only. Outside this scope the four-parent transfer equals its original probability.",
              "folds": folds, "overall": overall,
              "artifacts": {t: {k: v[k] for k in ("support","cal","sha256","source")} for t,v in batches.items()}}
    if "fold4" in tags:
        result["late"] = folds["fold4"]
    if set(tags) == {"fold4", "fold0"} or len(tags) == 5:
        real, sham = (overall["arms"][k] for k in ("real", "sham"))
        signals = {"lower_bill_nll_than_sham": real["bill_nll"] < sham["bill_nll"],
                   "positive_pooled_native_or_transfer": max(real["native_eligible"]["net"], real["transfer_all"]["net"]) > 0,
                   "nonnegative_late_transfer": result["late"]["arms"]["real"]["transfer_all"]["net"] >= 0}
        result["screen"] = {**signals, "expand": all(signals.values())}
        if len(tags) == 5:
            assert overall["rows"] == known.sum()
            result["qualifies_for_separate_partition"] = bool(real["transfer_all"]["net"] > max(0, sham["transfer_all"]["net"])
                                                              and signals["nonnegative_late_transfer"])
    dest = REPORT / ("readout_" + "_".join(tags) + ".json")
    dest.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(dest, result.get("screen"), flush=True)
    for k in ("histogram", "real", "sham"):
        a = overall["arms"][k]
        print(k, a["bill_nll"], a["native_eligible"]["net"], a["transfer_all"]["net"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tags", nargs="+")
    with threadpool_limits(1):
        main(parser.parse_args().tags)
