"""Resolve heterogeneous partner bookings into age- and position-matched counterparts."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import PROPOSAL, features
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/partner_role_transport_d06"
REPORT = ROOT / "reports" / ART.name
SOURCE = ART.parent / "booking_party_matching_d06"


def coupling(a, b):
    m, n = len(a), len(b)
    u, v = a[:, None], b[None, :]
    cost = np.minimum(3., np.abs(u - v) / 12.) + ((u < 16) != (v < 16))
    cost = np.where(np.isfinite(u) & np.isfinite(v), cost, .5)
    pos = np.arange(m)[:, None] / (m - 1) - np.arange(n)[None, :] / (n - 1)
    kernel = np.exp(-cost - .35 * np.abs(pos))
    for _ in range(500):
        kernel /= m * kernel.sum(1, keepdims=True)
        kernel /= n * kernel.sum(0, keepdims=True)
        if np.max(np.abs(kernel.sum(1) - 1 / m)) < 1e-13:
            break
    np.testing.assert_allclose(kernel.sum(1), 1 / m, atol=1e-10, rtol=0)
    np.testing.assert_allclose(kernel.sum(0), 1 / n, atol=1e-10, rtol=0)
    return kernel


def centered(x):
    known = np.isfinite(x)
    mean = np.nansum(x, axis=0) / known.sum(0).clip(1)
    return np.where(known, x - mean, 0.)


def individual_features(x, g, ids):
    with np.load(SOURCE / "pairs.npz") as z:
        pairs = dict(zip(z["booking"], z["real"], strict=True))
    group_rows = pd.Series(g).groupby(g, sort=True).indices
    age = x.Age.to_numpy(float)
    fees = x[FEES].to_numpy(float)
    paid = np.where((fees > 0).any(1), 1., np.where(np.isfinite(fees).all(1), 0., np.nan))
    observed = np.column_stack([x.CryoSleep.map({"True": 1., "False": 0.}).to_numpy(float), paid, np.log1p(fees)])
    extra = np.zeros((2, len(ids), observed.shape[1]))
    use = np.zeros(len(ids), bool)
    rng = np.random.default_rng(24635)
    for first, second in pairs.items():
        if first >= second:
            continue
        assert pairs[second] == first
        a, b = group_rows[first], group_rows[second]
        a, b = a[np.argsort(ids[a])], b[np.argsort(ids[b])]
        if min(len(a), len(b)) < 2:
            continue
        use[np.r_[a, b]] = True
        weights = coupling(age[a], age[b])
        axis = rng.integers(2)
        order = rng.permutation(weights.shape[axis])
        shuffle = np.empty_like(order)
        shuffle[order] = np.roll(order, 1)
        sham = np.take(weights, shuffle, axis=axis)
        for j, w in enumerate((weights, sham)):
            extra[j, a] = len(a) * w @ centered(observed[b])
            extra[j, b] = len(b) * w.T @ centered(observed[a])
            for ix in (a, b):
                np.testing.assert_allclose(extra[j, ix].sum(0), 0., atol=1e-9, rtol=0)
    names = ["role_sleep", "role_paid", *["role_" + c for c in FEES]]
    return [pd.DataFrame(value, columns=names) for value in extra], use


def fold(tag, data):
    tables, y, g, ids, use, parents = data
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    assert not np.isin(g[t], g[q]).any()
    path = ART / (tag + ".npz")
    signature = sha256(REPORT / "protocol.json")
    if not path.exists():
        scores = []
        for table in tables:
            cats = [k for k in table if k in CATEGORIES]
            pack = Pool(table.iloc[t], y[t], cat_features=cats, group_id=g[t], thread_count=1)
            model = CatBoostClassifier(**dict(SETTINGS, thread_count=1)).fit(pack)
            scores.append(model.predict_proba(table.iloc[q], thread_count=1)[:, 1])
        reference = ART.parent / PROPOSAL / "prediction_packet.npz" if tag == "full" else SOURCE / (tag + ".npz")
        with np.load(reference) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(scores[0], z["new" if tag == "full" else "real"])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, t=t, q=q, ids=ids[q], labels=y[t], eligible=use[q], p=scores, protocol=signature,
                            pair=sha256(SOURCE / "pairs.npz"))
        tmp.replace(path)
    with np.load(path) as z:
        for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t]), ("eligible", use[q]), ("protocol", signature),
                     ("pair", sha256(SOURCE / "pairs.npz"))):
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
    base = parents[int(tag.startswith("alt"))][q]
    delta = (logit(p[1:]) - logit(p[0])) * use[q]
    moved = replay(base, .5, expit(delta), .25, 1e-7)
    np.testing.assert_array_equal(moved[:, ~use[q]] >= .5, np.tile(base[~use[q]] >= .5, (2, 1)))
    return q, base, moved, p, delta, sha256(path)


def assess(prefix, data, scope, late):
    _, y, _, _, use, _ = data
    r = {"files": {}, "folds": {}}
    batches = []
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, moved, p, _, r["files"][tag] = fold(tag, data)
        batches.append((q, base, moved, p))
        r["folds"][tag] = [comparison(y[q], base, v)["net"] for v in moved]
        print(tag, r["folds"][tag], flush=True)
    q, base, moved, p = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    for name, sel in (("overall", np.ones(len(q), bool)), ("later", late[q]), ("paired_multis", use[q])):
        r[name] = {arm: dict(transfer=comparison(y[q[sel]], base[sel], moved[i, sel]),
                             native=comparison(y[q[sel]], p[0, sel], p[i+1, sel])) for i, arm in enumerate(("real", "sham"))}
    return r


def main():
    x, party, y, g, ids = features()
    extra, use = individual_features(x, g, ids)
    assert (use[:len(y)].sum(), use[len(y):].sum()) == (2191, 1057)
    parent_ids, labels, parent, known, late = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, parent_ids)
    np.testing.assert_array_equal(y, labels)
    base = pd.concat([x, party], axis=1)
    tables = [base, *(pd.concat([base, a], axis=1) for a in extra)]
    data = tables, y, g, ids, use, (parent, alt)
    r = {"protocol": sha256(REPORT / "protocol.json"), "reference": "59446939"}
    q, test_base, moved, _, delta, r["full"] = fold("full", data)
    r["changed_test"] = ((moved >= .5) != (test_base >= .5)).sum(1).tolist()
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    h, v = (r[k]["overall"]["real"]["transfer"]["net"] for k in ("fold", "alt"))
    r["eligible"] = min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["real"]["transfer"]["net"] >= 0 and r["changed_test"][0] > 0
    if r["eligible"]:
        freeze(ids[q], test_base, np.full(len(q), .5), expit(delta[0]), moved[0], r, version="rank_first_partner_role_transport", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
