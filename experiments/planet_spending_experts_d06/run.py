"""Nested planet experts within the original two spending contexts."""
import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit, logit

from experiments.booking_graph_variation_d05.export_tied_mean import MEMBERS, load_members
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from kaggle_workflow import sha256

REPORT = ROOT / "reports/planet_spending_experts_d06"
ART = ROOT / "artifacts"
PLANETS = ("Earth", "Europa", "Mars")
SPENDING_CACHE = ART / "causilo_spending_context_full.npz"


def log_odds(p):
    return logit(np.clip(p, .001, .999))


def adjusted(p, delta):
    return np.where(delta == 0, p, expit(log_odds(p) + delta))


def shuffle_bookings(groups, paid, labels, homes, k):
    # One donor planet per booking; unknown passengers keep their original fallback.
    idx = np.argsort(groups, kind="stable")
    bookings = np.split(idx, np.flatnonzero(np.diff(groups[idx])) + 1)
    strata = defaultdict(list)
    signature = 4 * paid.astype(int) + 2 * labels + (homes != "?").astype(int)
    for booking in bookings:
        present = booking[homes[booking] != "?"]
        if len(present):
            assert len(np.unique(homes[present])) == 1
            counts = tuple(np.bincount(signature[booking], minlength=8))
            strata[counts].append(present)
    rng = np.random.default_rng(13061 + k)
    shuffled = homes.copy()
    for rows in strata.values():
        donors = rng.permutation([homes[r[0]] for r in rows])
        for group_rows, donor in zip(rows, donors):
            shuffled[group_rows] = donor
    np.testing.assert_array_equal(shuffled == "?", homes == "?")
    for planet in PLANETS:
        np.testing.assert_array_equal(np.bincount(signature[homes == planet], minlength=8),
                                      np.bincount(signature[shuffled == planet], minlength=8))
    return shuffled, dict(bookings=len(bookings), changed_bookings=sum(
        int((shuffled[b] != homes[b]).any()) for b in bookings),
        changed_train_rows=int((shuffled != homes).sum()))


def estimator_factory(backend):
    if backend == "causilo":
        import torch
        torch.set_num_threads(1)
        return model_factory("causilo_full")
    from catboost import CatBoostClassifier
    return lambda: CatBoostClassifier(**{**SETTINGS, "thread_count": 1})


def predict(factory, backend, x, y, train, query):
    model = factory()
    options = {"cat_features": [c for c in x if c in CATEGORIES]} if backend == "tree" else {}
    if backend == "causilo":
        assert model.mode == "default" and model.random_state == 441 and model.max_context is None
    model.fit(x.iloc[train], y[train], **options)
    answer = model.predict_proba(x.iloc[query])[:, 1]
    del model
    gc.collect()
    return answer


def verify_causilo_cache(ids, k, t, historic_query):
    manifest = json.loads((ROOT / "reports/proposal_rank_first_spending_context/selection.json").read_text())
    assert sha256(SPENDING_CACHE) == manifest["source_files_sha256"]["full_validation_packet"]
    with np.load(ART / "causilo_full_d02" / f"fold{k}.npz") as z:
        np.testing.assert_array_equal(z["train"], t)
        np.testing.assert_array_equal(z["ids"], ids[historic_query])
        ordinary = z["p"]
    with np.load(SPENDING_CACHE) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["pooled"][historic_query], ordinary)
        return z["pooled"], z["conditional"]


def run_fold(backend, k, x, y, groups, ids, paid, homes, t, q, historic_query, factory):
    dest = REPORT / f"{backend}_fold{k}.npz"
    protocol = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            for key, expected in (("train", t), ("query", q), ("ids", ids[q]), ("protocol", protocol)):
                np.testing.assert_array_equal(z[key], expected)
        return
    assert x.shape[1] == 15 and not np.isin(groups[t], groups[q]).any()
    shuffled, detail = shuffle_bookings(groups[t], paid[t], y[t], homes[t], k)
    if backend == "tree":
        with np.load(ART / "booking_surname_origin_d05" / f"fold{k}_refit_tree.npz") as z:
            for key, expected in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
                np.testing.assert_array_equal(z[key], expected)
            ordinary = z["p"][0, 0]
        spending = np.empty(len(q))
    else:
        all_ordinary, all_spending = verify_causilo_cache(ids, k, t, historic_query)
        ordinary, spending = all_ordinary[q], all_spending[q]
    delta = np.zeros((2, len(q)))
    counts = {}
    for active in (False, True):
        bank = t[paid[t] == active]
        qi = np.flatnonzero(paid[q] == active)
        if backend == "tree":
            spending[qi] = predict(factory, backend, x, y, bank, q[qi])
        for planet in PLANETS:
            ask = qi[homes[q[qi]] == planet]
            s = []
            for j, route in enumerate((homes[t], shuffled)):
                train = t[(paid[t] == active) & (route == planet)]
                s.append(len(train))
                if len(ask) and len(np.unique(y[train])) == 2:
                    local = predict(factory, backend, x, y, train, q[ask])
                    w = len(train) / (len(train) + 512)
                    delta[j, ask] = w * (log_odds(local) - log_odds(spending[ask]))
            assert s[0] == s[1]
            counts[f"{int(active)}_{planet}"] = dict(train=s[0], query=len(ask), weight=s[0]/(s[0]+512))
    assert np.isfinite(delta).all() and np.isfinite(spending).all()
    assert (delta[:, homes[q] == "?"] == 0).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, ids=ids[q], query=q, train=t, protocol=protocol, ordinary=ordinary,
                        spending=spending, delta=delta, design=json.dumps(dict(shuffle=detail, cells=counts)))
    tmp.replace(dest)
    print(f"{backend} fold{k} saved", flush=True)


def summarize(backend, y, ids, anchor, known, late, paid, homes):
    folds, native, reference = {}, {}, {}
    q_all, ordinary_all, spend_all, delta_all = [], [], [], []
    for k in range(5):
        with np.load(REPORT / f"{backend}_fold{k}.npz") as z:
            q = z["query"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            q_all.append(q)
            ordinary_all.append(z["ordinary"])
            spend_all.append(z["spending"])
            delta_all.append(z["delta"])
            folds[k] = json.loads(z["design"].item())
    q = np.concatenate(q_all)
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(known))
    spend, ordinary, delta = np.concatenate(spend_all), np.concatenate(ordinary_all), np.hstack(delta_all)
    scopes = {"all": np.ones(len(q), bool), "later": late[q], "early": ~late[q]}
    scopes.update({f"fold{k}": np.isin(q, ix) for k, ix in enumerate(q_all)})
    scopes.update({f"{int(active)}_{p}": (paid[q] == active) & (homes[q] == p)
                   for active in (False, True) for p in (*PLANETS, "?")})

    def compare(a, b):
        return {s: comparison(y[q[m]], a[m], b[m]) for s, m in scopes.items()}

    for j, label in enumerate(("real", "shuffled")):
        native[label] = compare(spend, adjusted(spend, delta[j]))
        reference[label] = compare(anchor[q], adjusted(anchor[q], .5 * delta[j]))
    gate = (reference["real"]["all"]["net"] > max(0, reference["shuffled"]["all"]["net"])
            and reference["real"]["later"]["net"] >= 0
            and (native["real"]["all"]["net"] > 0 or native["real"]["all"]["after_log_loss"]
                 < native["real"]["all"]["before_log_loss"]))
    report = dict(backend=backend, parents=MEMBERS, source_sha256=sha256(Path(__file__)),
                  protocol_sha256=sha256(REPORT/"protocol.json"), folds=folds,
                  spending_vs_ordinary=compare(ordinary, spend), native_vs_spending=native,
                  transfer_vs_tied_mean=reference, historical_gate=gate)
    (REPORT/f"{backend}_results.json").write_text(json.dumps(report, indent=2)+"\n")
    print("pooled native/transfer", [(arm, native[arm]["all"]["net"], reference[arm]["all"]["net"])
                                     for arm in native], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("tree", "causilo"), required=True)
    parser.add_argument("--fold", choices=range(5), type=int)
    args = parser.parse_args()
    fields, y, groups, ids = load_manifest()
    aligned, truth, members, known, late = load_members()
    np.testing.assert_array_equal(ids, aligned)
    np.testing.assert_array_equal(y, truth)
    with np.load(DESIGN / "design.npz") as z:
        for key, expected in (("ids", ids), ("group", groups), ("y", y)):
            np.testing.assert_array_equal(z[key], expected)
        fold, reserved = z["folds"][0], z["reserved"][:len(y)]
    paid = fields[FEES].gt(0).any(axis=1).to_numpy()
    homes = fields.HomePlanet.fillna("?").to_numpy(str)
    assert set(np.unique(homes)) == {"?", *PLANETS}
    if args.backend == "tree":
        for c in CATEGORIES:
            fields[c] = fields[c].fillna("__MISSING__").astype(str)
    factory = estimator_factory(args.backend)
    for k in ([args.fold] if args.fold is not None else (4, 0, 1, 2, 3)):
        t = np.flatnonzero(~reserved & (fold[:len(y)] != k))
        q = np.flatnonzero(known & (fold[:len(y)] == k))
        run_fold(args.backend, k, fields, y, groups, ids, paid, homes, t, q,
                 np.flatnonzero(fold == k), factory)
    if all((REPORT / f"{args.backend}_fold{k}.npz").exists() for k in range(5)):
        summarize(args.backend, y, ids, members.mean(axis=0), known, late, paid, homes)


if __name__ == "__main__":
    main()
