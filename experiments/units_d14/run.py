"""Infer whole-booking sponsorship assignments from a discrete solo price law.

A complete zero receipt can be uncovered, or share one positive payer's budget.
For each allocation, compare two pricing models: a single rounded unit charged
k times and a sum of k independent units. No assignment is treated as observed.
Prior work checked equal allocations, companion means and cross-deck multiples.
Here the counts for all payers must jointly explain the observed companions.
"""

from pathlib import Path
from itertools import product
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve
from scipy.special import softmax, logsumexp
from threadpoolctl import threadpool_limits

from experiments.challenge_d13.readout import setup
from experiments.local_d14.evaluate import compare
from experiments.receipt_index_directions_d05.run import FEES, get_rows, teacher
from experiments.support_d13.run import fit
from online_iteration_d11 import odds

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts"
OUT = ART / "units_d14"


def price_law(cost, solo, home, deck, payers, max_order):
    """Earth etc. are handled separately. Shrink thin decks to their planet."""
    length = int(cost.max()) + 2
    pos = np.arange(length)
    tables = {}
    for key in set(zip(home[payers], deck[payers])):
        planet = solo & (home == key[0])
        if planet.sum() < 25:
            planet = solo
        own = planet & (deck == key[1])

        def density(mask):
            v = np.bincount(cost[mask], minlength=length).astype(float)
            return 0.72 * gaussian_filter1d(v, 1.4) + 0.28 * gaussian_filter1d(v, 42)

        pmf = density(own) + 80 * density(planet) / planet.sum()
        pmf /= pmf.sum()
        sums = pmf.copy()
        who = payers[(home[payers] == key[0]) & (deck[payers] == key[1])]
        values = cost[who]
        support = []
        for k in range(1, max_order + 1):
            if k > 1:
                sums = fftconvolve(sums, pmf)[:length].clip(0)
            repeated = np.interp(values / k, pos, pmf) / k
            # A broad outlier component limits the evidence in sparse cells.
            p = np.c_[repeated, sums[values]]
            support.append(np.log(0.95 * p + 0.05 / length))
        ll = np.stack(support, axis=1)
        for i, entry in zip(who, ll):
            tables[i] = entry - entry[0]
    return tables


def features(ids, group):
    df = pd.concat(
        [
            pd.read_csv(
                ROOT / f"data/official/{part}.csv",
                usecols=["PassengerId", "HomePlanet", "Cabin", "Name", "Age", "CryoSleep", *FEES],
            )
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, df.PassengerId)
    bills = df[FEES].to_numpy()
    known = np.isfinite(bills).all(1)
    observed = np.nansum(bills, axis=1)
    cost = np.rint(observed + 0.5 * (bills > 0).sum(1)).astype(int)
    size = np.bincount(group)[group]
    solo = known & (cost > 0) & (size == 1)
    payer = known & (cost > 0) & (size > 1)
    zero = known & (cost == 0) & (size > 1)
    home = df.HomePlanet.fillna(df.groupby(group).HomePlanet.transform("first")).fillna("?").to_numpy()
    deck = df.Cabin.str[0].fillna("?").to_numpy()
    family = df.Name.str.split().str[-1].fillna("?").to_numpy()
    berth = df.Cabin.fillna("?").to_numpy()
    sleep = df.CryoSleep.eq(True).to_numpy()
    minor = df.Age.lt(13).to_numpy()
    paid = np.flatnonzero(payer)
    assert not np.isin(group[solo], group[paid]).any()
    tables = price_law(cost, solo, home, deck, paid, int(size.max()))
    edges = np.zeros((len(ids), 2, 9))
    coverage = []
    cache = {}
    for m in df.groupby(group).indices.values():
        p, u = m[payer[m]], m[zero[m]]
        if not len(p) or not len(u):
            continue
        n, r = len(p), len(u)
        if (n, r) not in cache:
            opts = np.array(list(product(range(n + 1), repeat=r)))
            assign = opts[:, :, None] == np.arange(n)[None, None, :]
            cache[n, r] = opts, assign, assign.sum(1)
        opts, A, counts = cache[n, r]

        def same(x):
            return (x[u, None] == x[p]) & (x[u, None] != "?")

        aff = (1 + same(family).astype(float)) * (1 + same(berth).astype(float))
        link = np.where(sleep[u], 0.15, np.where(minor[u], 0.65, 0.35))[:, None]
        prior = np.c_[link * aff / aff.sum(1, keepdims=True), 1 - link]
        prior_ll = np.log(prior[np.arange(r), opts]).sum(1)
        evidence = sum(tables[i][counts[:, j]] for j, i in enumerate(p))
        logpost = prior_ll[:, None] + evidence
        prob = softmax(logpost, axis=0)
        marginal = np.einsum("aw,auj->wuj", prob, A)
        coverage.append(np.r_[logsumexp(logpost, axis=0), marginal.sum(axis=(1, 2)), r])
        for k, W in enumerate(marginal):
            # Compare inferred fractional payments against no sharing.
            per_payer = prob[:, k] @ (counts / (counts + 1))
            per_peer = np.einsum("a,auj,aj->uj", prob[:, k], A, 1 / (1 + counts))
            trans = per_peer @ bills[p]
            np.testing.assert_allclose(trans.sum(0), per_payer @ bills[p], atol=1e-8)
            share = trans / (trans.sum(1, keepdims=True) + 1.0)
            mix = 2 * (share[:, 1] + share[:, 2]) - 1
            likelihood = W.sum(1)
            edges[u, k] = np.c_[
                likelihood,
                likelihood * mix,
                likelihood * minor[u],
                likelihood * sleep[u],
                likelihood[:, None] * share,
            ]
            intensity = bills[p] / observed[p, None]
            edges[p, k] = np.c_[
                per_payer,
                per_payer * (2 * intensity[:, 1:3].sum(1) - 1),
                per_peer.T @ minor[u],
                per_peer.T @ sleep[u],
                per_payer[:, None] * intensity,
            ]
    info = np.stack(coverage)
    summary = dict(
        orders=len(info),
        payers=int(np.sum(payer & (edges[:, 0, 0] > 0))),
        no_charge=int(info[:, -1].sum()),
        expected_covered=info[:, 2:4].sum(0).round(3).tolist(),
        mean_log_ratio_to_no_sharing=info[:, :2].mean(0).round(4).tolist(),
    )
    return edges, dict(payer=payer, zero=zero), summary


def estimate(s, x, gate):
    ids, g, y, _, _, views, _, _ = s
    n = len(y)
    shifts = {k: np.full(length, np.nan) for k, length in [("fold", n), ("alt", n), ("delta", 4277)]}
    for tag in views:
        t, q = get_rows(tag)
        assert not np.intersect1d(g[t], g[q]).size
        scores = teacher(tag, ids, t, q)[0]
        active = gate[t] & (x[t, 0] > 0)
        rows = t[active]
        a = x[rows]
        b = x[q] * gate[q, None]
        scale = np.maximum(a.std(0), 0.09)
        # Estimate one common correction on booking-cross-fitted training risks.
        beta = fit(a / scale, scores[: len(t)][active], y[rows], 0.20 * len(rows), 0)
        d = b / scale @ beta
        if tag == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            shifts["delta"][:] = d
        else:
            shifts[tag[:-1]][q] = d
    return shifts


def sha(ids, c):
    frame = pd.DataFrame(dict(PassengerId=ids, Transported=c))
    return hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()


def main():
    s = setup()
    ids, g, y, current, held, views, anchors, _ = s
    n = len(y)
    with np.load(ART / "local_d14/reference.npz") as z:
        for key, array in [("ids", ids), ("y", y), ("group", g), ("known", anchors["fold"][2])]:
            np.testing.assert_array_equal(z[key], array)
        base = z["primary"]
        np.testing.assert_allclose(base[n:], current[n:], atol=1e-12, rtol=0)
    bills = {}
    for arm in ["retail_both", "censor_pay"]:
        with np.load(ART / f"bills_d14/{arm}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            for key in ("fold", "alt", "delta"):
                bills[key] = bills.get(key, 0) + z[key]
    seen = {
        json.loads(p.read_text()).get("file_sha256")
        for p in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    seen.update(hashlib.sha256(p.read_bytes()).hexdigest() for p in ART.glob("proposal_d14_*/submission.csv"))

    def evaluate(shift):
        metrics = {}
        for split, ref in [("fold", base), ("alt", anchors["alt"][1])]:
            mask = anchors[split][2]
            np.testing.assert_array_equal(np.isfinite(shift[split]), mask)
            metrics[split] = compare(y, ref, shift[split], np.flatnonzero(mask))
            metrics[split]["net_folds"] = [
                compare(y, ref, shift[split], views[split + str(k)][0])["net"] for k in range(5)
            ]
        metrics["matched"] = compare(y, base, shift["fold"], np.flatnonzero(held))
        assert np.isfinite(shift["delta"]).all()
        decision = odds(current[n:]) + shift["delta"] >= 0
        out = sha(ids[n:], decision)
        change = decision != (current[n:] >= 0.5)
        metrics.update(changes=int(change.sum()), csv_sha256=out, duplicate=out in seen)
        return metrics, change

    x, masks, diagnostics = features(ids, g)
    print(diagnostics, flush=True)
    baseline, edits = evaluate(bills)
    report = dict(
        reference="59789584",
        bills=baseline,
        pricing=diagnostics,
        screen="Two laws, two roles. Historical data reused. No strength sweep.",
        results={},
    )
    candidates = []
    for k, law in enumerate(("repeated", "sum")):
        for role, rows in masks.items():
            name = law + "_" + role
            shift = estimate(s, x[:, k], rows)
            metrics, flip = evaluate(shift)
            joined, allflip = evaluate({field: shift[field] + bills[field] for field in bills})
            metrics.update(bills_overlap=int((edits & flip).sum()), with_bills=joined)
            report["results"][name] = metrics
            print(name, metrics, flush=True)
            if not metrics["duplicate"] and all(
                metrics[part]["net"] > 0 and metrics[part]["log_gain"] > 0 for part in ["fold", "alt"]
            ):
                candidates.append((name, metrics, shift))
    exported = []
    OUT.mkdir(exist_ok=True, parents=True)
    for name, metrics, shift in sorted(candidates, key=lambda val: -val[1]["fold"]["net"]):
        if metrics["csv_sha256"] in seen or len(exported) >= 2:
            continue
        seen.add(metrics["csv_sha256"])
        path = OUT / (name + ".npz")
        np.savez_compressed(path, ids=ids[n:], **shift)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            for key in shift:
                np.testing.assert_array_equal(z[key], shift[key])
        exported.append(name)
    report["exports"] = exported
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
