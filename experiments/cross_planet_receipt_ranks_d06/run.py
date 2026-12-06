"""Test cross-planet transfer using outcome-blind conditional ranks of the two bill subtotals."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import FEES, get_rows, odds
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "cross_planet_receipt_ranks_d06"
REPORT = ROOT / "reports" / OUT.name
HOMES = ("Earth", "Mars")
DOMAINS = ("other_origin", "same_origin", "pooled_origins")


def roster(ids):
    x = pd.concat([pd.read_csv(ROOT / f"data/official/{s}.csv").drop(columns="Transported", errors="ignore")
                   for s in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(x.PassengerId, ids)
    fees = x[FEES].to_numpy()
    home = x.HomePlanet.fillna("?").to_numpy(str)
    subtotals = np.stack([fees[:, [0, 3, 4]].sum(axis=1), fees[:, [1, 2]].sum(axis=1)], axis=1)
    indicators = fees > 0
    patterns = indicators @ (2 ** np.arange(5))
    size = x.groupby(x.PassengerId.str[:4]).PassengerId.transform("size").to_numpy()
    eligible = (size == 1) & np.isin(home, HOMES) & np.isfinite(fees).all(axis=1) & (subtotals > 0).all(axis=1)
    cat = x[["Destination", "CryoSleep", "VIP"]].copy()
    cat["deck"], cat["side"] = x.Cabin.str[0], x.Cabin.str[-1]
    shares = fees / np.maximum(subtotals[:, [0, 1, 1, 0, 0]], 1)
    reg = np.column_stack([x.Age, pd.get_dummies(cat.astype("string").fillna("?"), dtype=float),
                           indicators, shares[:, [0, 1, 3]]]).astype(float)
    return home, subtotals, patterns, eligible, reg


def midrank(sorted_values, x):
    lo = np.searchsorted(sorted_values, x)
    hi = np.searchsorted(sorted_values, x, side="right")
    return (lo + hi + 1.) / (2 * (len(sorted_values) + 1))


def nearest_cdf(axis, outcomes, control, ask_axis, ask_outcomes):
    n = min(48, len(axis))
    answers = np.empty((2, len(ask_axis)))
    for start in range(0, len(ask_axis), 128):
        sl = slice(start, start+128)
        take = np.argsort(abs(ask_axis[sl, None]-axis[None]), axis=1, kind="stable")[:, :n]
        point = ask_outcomes[sl, None]
        for j, v in enumerate((outcomes, control)):
            a = v[take]
            answers[j, sl] = (.5 + (a < point).sum(axis=1) + .5*(a == point).sum(axis=1)) / (n+1)
    return answers, n


def coordinates(values, pattern, bank, ask, seed):
    assert not np.intersect1d(bank, ask).size and len(bank)
    order = np.random.default_rng(seed).permutation(bank)
    b, q = values[order], values[ask]
    pb, pq = pattern[order], pattern[ask]
    src = [np.sort(v) for v in b.T]
    global_b = np.column_stack([midrank(v, b[:, i]) for i, v in enumerate(src)])
    global_q = np.column_stack([midrank(v, q[:, i]) for i, v in enumerate(src)])
    marginal = global_q.copy()
    patterns = {k: (pb == k, np.flatnonzero(pq == k)) for k in np.unique(pq)}
    for near, target in patterns.values():
        n = near.sum()
        if n:
            local = np.column_stack([midrank(np.sort(b[near, j]), q[target, j]) for j in range(2)])
            marginal[target] = (n*local + 32*global_q[target]) / (n+32)
    slots = np.tile(marginal, (5, 1, 1))
    for j in (0, 1):
        dep = 1-j
        sham = b[:, dep].copy()
        rng = np.random.default_rng(seed+101+dep)
        for k in np.unique(pb):
            ix = np.flatnonzero(pb == k)
            sham[ix] = rng.permutation(sham[ix])
        pair, _ = nearest_cdf(global_b[:, j], b[:, dep], sham, global_q[:, j], q[:, dep])
        conditional = pair.copy()
        for near, target in patterns.values():
            if near.any():
                local, n = nearest_cdf(global_b[near, j], b[near, dep], sham[near],
                                       global_q[target, j], q[target, dep])
                conditional[:, target] = (n*local + 32*pair[:, target]) / (n+32)
        slots[1+2*j:3+2*j, :, dep] = conditional
    assert np.isfinite(slots).all() and np.all((slots>0) & (slots<1))
    return slots


def worker(tag, ids, y, data):
    t, q = get_rows(tag)
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    home, values, patterns, eligible, reg = data
    train = t[eligible[t]]
    ask = q[eligible[q]]
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        load(tag, ids, y, data)
        return
    ranks = np.full((5, len(ids), 2), np.nan)
    for j, name in enumerate(HOMES):
        group = train[home[train] == name]
        held = ask[home[ask] == name]
        banks = np.array_split(np.random.default_rng(11851+j).permutation(group), 2)
        held_ranks = []
        for k, bank in enumerate(banks):
            other = banks[1-k]
            val = coordinates(values, patterns, bank, np.r_[other, held], 6202+j*2+k)
            ranks[:, other] = val[:, :len(other)]
            held_ranks.append(val[:, len(other):])
        ranks[:, held] = np.mean(held_ranks, axis=0)
    pred = np.full((len(DOMAINS), 5, len(ask)), np.nan)
    fits = {"Earth": train[home[train] == "Earth"], "Mars": train[home[train] == "Mars"], "both": train}
    for a in range(5):
        x = np.column_stack([reg, ranks[a]])
        for origin, s in fits.items():
            model = HistGradientBoostingClassifier(max_iter=95, learning_rate=.06, max_leaf_nodes=9,
                        min_samples_leaf=18, l2_regularization=5., early_stopping=False, random_state=441)
            model.fit(x[s], y[s])
            p = model.predict_proba(x[ask])[:, 1]
            if origin == "both":
                pred[2, a] = p
            else:
                own = home[ask] == origin
                pred[1, a, own] = p[own]
                pred[0, a, ~own] = p[~own]
    assert np.isfinite(pred).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, q=q, train=train, ask=ask, ids=ids[ask], labels=y[train],
                        p=pred, protocol=sha256(REPORT / "protocol.json"))
    tmp.replace(dest)
    print(tag, len(train), len(ask), flush=True)


def load(tag, ids, y, data):
    t, q = get_rows(tag)
    eligible = data[3]
    s, ask = t[eligible[t]], q[eligible[q]]
    with np.load(OUT / f"{tag}.npz") as z:
        for field, v in (("t", t), ("q", q), ("train", s), ("ask", ask),
                         ("ids", ids[ask]), ("labels", y[s]), ("protocol", sha256(REPORT / "protocol.json"))):
            np.testing.assert_array_equal(z[field], v)
        p = z["p"]
    assert p.shape == (3, 5, len(ask)) and np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    return q, ask, p


def evaluate(prefix, ids, y, data, known, later, refs, audit_mask=None):
    n = len(y)
    targets = {"older_tie": refs[0, :n].copy(), "tied_mean": refs.mean(0)[:n].copy()} if prefix == "fold" else {
        "independent": np.full(n, np.nan)}
    predictions = np.full((3, 5, n), np.nan)
    folds = {}
    for k in range(5):
        tag = f"{prefix}{k}"
        q, ask, p = load(tag, ids, y, data)
        assert np.isnan(predictions[:, :, ask]).all()
        if prefix == "alt":
            with np.load(ART / "independent_booking_partition_d05" / f"fold{k}_readouts.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                targets["independent"][q] = z["parent"]
        predictions[:, :, ask] = p
        lead = list(targets.values())[-1]
        mean = expit(odds(p[0, [1, 3]]).mean(axis=0))
        candidate = replay(lead[ask], p[0, 0], mean, .25, 1e-7)
        folds[tag] = dict(eligible=len(ask), net=comparison(y[ask], lead[ask], candidate)["net"])
    valid = known if prefix == "fold" else np.ones(n, bool)
    home, _, _, active, _ = data
    eligible = active[:n] & valid
    np.testing.assert_array_equal(np.isfinite(predictions), np.broadcast_to(eligible, predictions.shape))
    scopes = {"overall": valid, "eligible": eligible, "later": later, "Earth": eligible & (home[:n]=="Earth"),
              "Mars": eligible & (home[:n]=="Mars")}
    if audit_mask is not None:
        scopes["old_unanimous"] = audit_mask
    summary = {}
    for i, name in enumerate(DOMAINS):
        marginal, first, first_sham, reverse, reverse_sham = predictions[i][:, eligible]
        means = {key: expit((odds(a)+odds(b))/2) for key, a, b in (
            ("real", first, reverse), ("sham", first_sham, reverse_sham))}
        native = {f: comparison(y[eligible], marginal, v) for f, v in means.items()}
        coverage = {}
        if audit_mask is not None:
            # Restrict raw classifier votes to eligible rows; source-only classifiers
            # do not make native predictions for passengers outside the experiment.
            choose = audit_mask[eligible]
            original = targets["older_tie"][eligible][choose]
            truth = y[eligible][choose]
            for arm, v in {"marginal": marginal, **means}.items():
                comp = comparison(truth, original, v[choose])
                coverage[arm] = {key: comp[key] for key in ("rows", "fixed", "harmed")}
            prior_correct = (original >= .5) == truth
            genuine = (means["real"][choose] >= .5) != (original >= .5)
            marginal_dissent = (marginal[choose] >= .5) != (original >= .5)
            coverage["real_new_beyond_marginal"] = {
                "fixed": int((genuine & ~marginal_dissent & ~prior_correct).sum()),
                "harmed": int((genuine & ~marginal_dissent & prior_correct).sum())}
        transfer = {}
        for ref, base in targets.items():
            arms = {}
            for label, m in means.items():
                pred = base.copy()
                pred[eligible] = replay(base[eligible], marginal, m, .25, 1e-7)
                arms[label] = {scope: comparison(y[mask], base[mask], pred[mask]) for scope, mask in scopes.items()}
            transfer[ref] = arms
        summary[name] = dict(native=native, prior_unanimous_native_votes=coverage, transfer=transfer)
    return dict(folds=folds, eligible=int(eligible.sum()), results=summary)


def main():
    ids, y, refs, known, later = load_members()
    data = roster(ids)
    OUT.mkdir(exist_ok=True)
    for k in range(5):
        worker(f"fold{k}", ids, y, data)
    # Draw the old consensus only after all historical training finishes.
    from experiments.author_ensemble_forecasts_d05.coverage import remaining
    previous, held_ids, _, subset = remaining()
    np.testing.assert_array_equal(ids[:len(y)][known], held_ids)
    assert previous["remaining"] == 145
    audit_mask = np.zeros(len(y), bool)
    audit_mask[np.flatnonzero(known)] = subset
    historical = evaluate("fold", ids, y, data, known, later, refs, audit_mask)
    primary = historical["results"]["other_origin"]
    native = primary["native"]["real"]
    scored = primary["transfer"]["tied_mean"]
    passed = (scored["real"]["overall"]["net"] > max(0, scored["sham"]["overall"]["net"])
              and scored["real"]["later"]["net"] >= 0
              and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    report = dict(protocol=sha256(REPORT / "protocol.json"), historical=historical, repeat=bool(passed), eligible=False)
    if passed:
        for k in range(5):
            worker(f"alt{k}", ids, y, data)
        extra = evaluate("alt", ids, y, data, known, later, refs)
        scores = extra["results"]["other_origin"]["transfer"]["independent"]
        report.update(independent=extra, eligible=(scores["real"]["overall"]["net"] > max(0, scores["sham"]["overall"]["net"])))
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(historical["eligible"], native["net"], scored["real"]["overall"]["net"],
          scored["sham"]["overall"]["net"], report["repeat"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
