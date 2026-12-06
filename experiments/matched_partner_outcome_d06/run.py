"""Condition on observed outcomes in a different booking linked by the frozen manifest."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import features
from experiments.catboost_single_missing_d03.run import FEES, fit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/matched_partner_outcome_d06"
REPORT = ROOT / "reports" / ART.name
PAIR_FILE = ART.parent / "booking_party_matching_d06/pairs.npz"
ARMS = ("real", "distance", "sham_link", "sham_outcome")


def nuisance(frame, y, g, t, q):
    window = (g - 1) // 64
    windows = np.random.default_rng(29627).permutation(np.unique(window[t]))
    folds = np.array_split(windows, 3)
    out = np.full(len(g), np.nan)
    queries = []
    for held_windows in folds:
        held = np.isin(window[t], held_windows)
        train, held = t[~held], t[held]
        assert not np.intersect1d(window[train], window[held]).size
        tree = fit(frame, y, train)
        out[held] = tree.predict_proba(frame.iloc[held])[:, 1]
        queries.append(tree.predict_proba(frame.iloc[q])[:, 1])
    out[q] = np.mean(queries, axis=0)
    return out


def donor_features(t, rows, g, paid, labels, p, links):
    donor = links[g[rows]]
    size = len(links)
    count_by_booking = np.bincount(g[t], minlength=size)
    count = count_by_booking[np.maximum(donor, 0)]
    avail = (donor >= 0) & (count > 0)
    assert np.all(donor[avail] != g[rows[avail]])
    assert np.all((donor[avail] - 1) // 64 == (g[rows[avail]] - 1) // 64)
    residual = labels - p[t]
    signed = (2 * paid[t].astype(float) - 1) * residual
    sums = np.column_stack([np.bincount(g[t], weights=w, minlength=size) for w in (residual, signed)])
    design = np.zeros((len(rows), 4))
    design[avail, :2] = sums[donor[avail]] / np.sqrt(count[avail, None])
    design[:, 2:] = design[:, :2] * (2 * paid[rows, None].astype(float) - 1)
    return design, avail


def estimate(z, x, labels, groups):
    _, inv, counts = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / counts[inv]
    w *= 2048 / w.sum()
    design = np.column_stack([np.ones(len(z)), z, x])
    pen = np.array([4., 8., 16., 16., 16., 16.])
    def objective(beta):
        eta = z + design @ beta
        loss = w @ (np.logaddexp(0, eta) - labels * eta) + .5 * (pen * beta) @ beta
        grad = design.T @ (w * (expit(eta) - labels)) + pen * beta
        return loss, grad
    result = minimize(objective, np.zeros(6), jac=True, method="L-BFGS-B", options={"ftol": 1e-12})
    assert result.success
    return result.x


def generate(tag, data):
    frame, y, g, ids, paid, home, links, centers = data
    t, q = get_rows(tag)
    assert not np.isin(g[q], g[t]).any()
    p = nuisance(frame, y, g, t, q)
    zt, zq = logit(p[t]), logit(p[q])
    permuted = y[t].copy()
    risk = np.minimum(4, (p[t] * 5).astype(int))
    cells = 10 * home[t] + 5 * paid[t] + risk
    rng = np.random.default_rng(59231)
    for k in np.unique(cells):
        sel = cells == k
        permuted[sel] = rng.permutation(permuted[sel])
    params, delta, offset, observed = [], [], [], []
    for arm in ARMS:
        pairing = links["real" if arm == "sham_outcome" else arm]
        labels = permuted if arm == "sham_outcome" else y[t]
        a, have = donor_features(t, t, g, paid, labels, p, pairing)
        b, known = donor_features(t, q, g, paid, y[t], p, pairing)
        coef = estimate(zt[have], a[have], y[t][have], g[t][have])
        params.append(coef)
        delta.append(b @ coef[2:])
        offset.append(zq * (1 + coef[1]) + coef[0])
        observed.append(known)
    path = ART / (tag + ".npz")
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, t=t, q=q, ids=ids[q], labels=y[t], p=p[np.r_[t, q]], perm=permuted,
                        coef=params, delta=delta, offset=offset, observed=observed, pairs=sha256(PAIR_FILE),
                        protocol=sha256(REPORT / "protocol.json"))
    temp.replace(path)


def forecast(tag, data):
    _, y, _, ids, _, _, _, centers = data
    path = ART / (tag + ".npz")
    if not path.exists():
        generate(tag, data)
    t, q = get_rows(tag)
    base = centers[int(tag.startswith("alt"))][q]
    with np.load(path) as z:
        for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t]), ("pairs", sha256(PAIR_FILE)),
                     ("protocol", sha256(REPORT / "protocol.json"))):
            np.testing.assert_array_equal(z[k], v)
        delta, offset, have, coef = (z[k] for k in ("delta", "offset", "observed", "coef"))
    assert (delta[~have] == 0).all()
    moved = replay(base, .5, expit(delta), .5, 1e-7)
    np.testing.assert_array_equal((moved >= .5)[~have], np.broadcast_to(base >= .5, have.shape)[~have])
    return q, base, moved, expit(offset), expit(offset + delta), have, delta, coef, sha256(path)


def assess(prefix, data, scope, late):
    y = data[1]
    batches = []
    r = {"folds": {}, "files": {}}
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, moved, initial, revised, have, _, coef, r["files"][tag] = forecast(tag, data)
        batches.append((q, base, moved, initial, revised, have))
        r["folds"][tag] = {"weights": coef.tolist(), "net": {arm: comparison(y[q], base, v)["net"] for arm, v in zip(ARMS, moved)}}
        print(tag, r["folds"][tag]["net"], flush=True)
    q, base, moved, initial, revised, have = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    for label, sel in (("overall", np.ones(len(q), bool)), ("later", late[q])):
        r[label] = {arm: {"available": int(have[a, sel].sum()), "native": comparison(y[q[sel]], initial[a, sel], revised[a, sel]),
                          "transfer": comparison(y[q[sel]], base[sel], moved[a, sel])} for a, arm in enumerate(ARMS)}
    return r


def main():
    x, extra, y, g, ids = features()
    order, labels, center, known, late = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_array_equal(y, labels)
    paid = (x[FEES].to_numpy() > 0).any(1)
    _, home = np.unique(x.HomePlanet, return_inverse=True)
    links = {}
    with np.load(PAIR_FILE) as z:
        for arm, col in (("real", "real"), ("distance", "distance"), ("sham_link", "sham")):
            links[arm] = np.full(g.max() + 1, -1, int)
            links[arm][z["booking"]] = z[col]
    data = pd.concat([x, extra], axis=1), y, g, ids, paid, home, links, (center, alt)
    r = {"protocol": sha256(REPORT / "protocol.json"), "reference": "59446939"}
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    h, v = (r[k]["overall"]["real"]["transfer"]["net"] for k in ("fold", "alt"))
    vs_control = any(r[k]["overall"]["real"]["transfer"]["net"] > r[k]["overall"]["sham_outcome"]["transfer"]["net"] for k in ("fold", "alt"))
    r["eligible"] = min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["real"]["transfer"]["net"] >= 0 and vs_control
    if r["eligible"]:
        q, base, moved, _, _, have, delta, _, r["full"] = forecast("full", data)
        r["full_reachable"] = int(have[0].sum())
        freeze(ids[q], base, np.full(len(q), .5), expit(delta[0]), moved[0], r, version="rank_first_matched_partner_outcome", weight=.5)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
