"""Can a shifted charge outweigh three negative base classifications on held-out orders?"""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    aligned_prices as ap,
    booking3,
    calibration_average,
    late_stable,
    late_transfer,
)
from experiments.local_d14.roster_contrasts import ART, CACHE, REPORT

ARMS = ("aligned", "training_only", "raw", "displaced", "without_consent")
equal = np.testing.assert_array_equal


def signals(x, g):
    for h, i, L, w, a, r, svc in ap.inputs(x, g):
        if h == 2:
            continue
        allowed = x.HomePlanet.notna().to_numpy()[i]
        index = i[allowed]
        main = L - ap.AGE[h, a] - ap.ROUTE[h, r]
        variants = []
        for v, d in [(main, 0.0), (L, 0.0), (main, 10.0)]:
            variants.append(
                [ap.neighbors(g[index], v[allowed], w[allowed], shift) for shift in (-ap.PEAK[h] - d, 0.0)]
            )
        yield index, svc[allowed], variants


def choose(graphs, n, fold=None, training_size=None):
    test = fold is None
    if not test:
        training_size = n
    cut = np.zeros((len(ARMS), n), bool)
    for i, svc, variants in graphs:

        def count(pair, train=False):
            u, v, k = pair
            if train:
                use = i[v] < training_size
                if not test:
                    labels = np.r_[fold, np.full(int(i.max()) + 1, -1)]
                    use &= labels[i[v]] != labels[i[u]]
                u, k = u[use], k[use]
            return np.bincount(u, weights=k, minlength=len(i))

        def threshold(edges, train=False):
            low, same = [count(pair, train) for pair in edges]
            return ((low + 0.25) > np.exp(2) * (same + 0.25)) & svc

        main, raw, off = map(threshold, variants)
        cut[:, i[i < n]] = np.stack([main, threshold(variants[0], True), raw, off, main])[:, i < n]
    return cut


def propose(cut, ranked, pair, regional, full):
    agree = np.maximum.reduce([ranked, pair, regional]) < 0.5
    consent = full >= 0.5
    selection = cut & agree
    selection[:-1] &= consent
    # The no-consent control is a classification-only ablation.
    p = np.where(selection, np.maximum(0.5, full), ranked)
    return p, selection


def test(graphs, ids, n):
    names, b = late_stable.scored()
    equal(names, ids[n:])
    with np.load(CACHE / "aligned.npz") as z:
        equal(z["ids"], ids)
        # The complete ranked stage is named paid in the aligned cache.
        raw = [z[k][n:] for k in ("paid", "global_pair", "regional")]
    with np.load(CACHE / "late_stable.npz") as z:
        equal(z["ids"], names)
        full = z["after"]
        keep = (z["parent"] >= 0.5) != (b >= 0.5)
        assert keep.sum() == 24
    allcuts = choose(graphs, len(ids), training_size=n)[:, n:]
    _, pick = propose(allcuts, *raw, full)
    pick &= (b < 0.5) & ~keep
    chosen = pick[0]
    overlap = {}
    for path in sorted((REPORT.parent / "online_iteration_d14" / "attempts").glob("*.json")):
        tab = pd.read_csv(ART / path.stem / "submission.csv")
        equal(tab.PassengerId, names)
        diff = (b >= 0.5) != tab.Transported.to_numpy()
        overlap[path.stem] = int(np.sum(chosen & diff))
    return dict(
        changes=pick.sum(1).tolist(),
        overlap=overlap,
        passenger_ids=names[chosen].tolist(),
        training_supported=int((chosen & pick[1]).sum()),
    )


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    graphs = list(signals(x, g))
    prices = []
    baselines = []
    picks = []
    for key in late_transfer.PANELS:
        f, v, ref = late_transfer.inputs(key, ids, g, n)
        assert not any(np.intersect1d(g[:n][f == k], g[:n][f != k]).size for k in np.unique(f))
        cuts = choose(graphs, n, f)
        b = ref["ranked"]
        scores, selection = propose(cuts, b, ref["global_pair"], ref["regional"], v)
        equal((scores >= 0.5) != (b >= 0.5), selection)
        prices.append(scores)
        baselines.append(b)
        picks.append(selection)
    pred = np.stack(prices, axis=1)
    baselines = np.stack(baselines)
    picks = np.stack(picks, axis=1)
    orders = calibration_average.uncertainty(g[:n], y, baselines, pred)
    blocks = calibration_average.uncertainty((g[:n] - 1) // 64, y, baselines, pred)
    results = {}
    for j, (name, mask) in enumerate(zip(ARMS, picks, strict=True)):

        def count(ix):
            return [(mask[:, ix] & cond[ix]).sum(1).tolist() for cond in (y == 1, y == 0)]

        row = dict(
            fixed_harmed=count(np.arange(n)),
            net=orders[j, 0].tolist(),
            net_blocks=blocks[j, 0].tolist(),
            log_gain=orders[j, 1].tolist() if j < 4 else None,
        )
        if j == 0:
            row["planets"] = {ap.HOME[h]: count(i[i < n]) for h, (i, _, _) in enumerate(graphs)}
            row["unique"] = int(mask.any(0).sum())
        results[name] = row
        print(name, row, flush=True)
    trial = test(graphs, ids, n)
    print(trial)
    out = dict(
        protocol="9497c820",
        panels=late_transfer.PANELS,
        arms=ARMS,
        results=results,
        test=trial,
        limits="The threshold was chosen after reviewing counts, transport rates and unlabeled disagreements. Development outcomes are shared. Gains are against unanimous base decisions, not an estimate of the scored submission.",
    )
    (REPORT / "aligned_decisions.json").write_text(json.dumps(out, indent=2) + "\n")


def audit():
    from experiments.local_d14 import extra_transfer as extra, price_anchors

    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    graphs = list(signals(x, g))
    fields = dict(price_anchors.inputs(x, g))

    def independent(t, q):
        out = np.full(len(ids), np.nan)
        assert not np.intersect1d(g[t], g[q]).size
        for name in ("Earth", "Mars"):
            tab = fields[name]
            i = tab[0]
            a, b = np.flatnonzero(np.isin(i, t)), np.flatnonzero(np.isin(i, q))
            pred, _ = price_anchors.forecast(tab, a, b, y[i[a]])
            out[i[b]] = pred[1]
        return out

    prior = json.loads((REPORT / "aligned_decisions.json").read_text())
    candidates = ids[n:]
    selected = np.isin(candidates, prior["test"]["passenger_ids"])
    equal(prior["test"], test(graphs, ids, n))
    names, incumbent = late_stable.scored()
    equal(names, candidates)
    assert selected.sum() == 6 and (x.HomePlanet.iloc[n:].to_numpy()[selected] == "Mars").all()
    indices = np.flatnonzero(selected) + n
    f, raw, stages, refs = extra.source("test", x, y, g, ids)
    inner = extra.refits(None, "test", x, y, g, ids, f, raw)
    best, alternatives = extra.decisions(f, stages, inner, refs["official"])
    equal(best >= 0.5, incumbent >= 0.5)
    relaxed = alternatives["relaxed"]["main"]
    equal((relaxed >= 0.5)[selected].sum(), 5)
    anchor = independent(np.arange(n), np.arange(n, len(ids)))[indices]
    assert np.isfinite(anchor).all()
    # Recompute normalized amounts directly. Change the bank only, leaving queries fixed.
    h, i, L, w, a, r, _ = list(ap.inputs(x, g))[1]
    known = x.HomePlanet.notna().to_numpy()[i]
    Z = L - ap.AGE[h, a] - ap.ROUTE[h, r]
    q = np.searchsorted(i, indices)
    equal(i[q], indices)
    gap = Z[None, :] - Z[q, None]
    s = np.sqrt(w[None, :] ** 2 + w[q, None] ** 2 + 0.15**2)

    def ratio(bank):
        keep = known[None, :] & np.isin(i, bank) & (g[indices, None] != g[i])

        def mass(delta):
            e = (gap + delta) / s
            return 0.25 + np.where(keep & (abs(e) <= 6), np.exp(-0.5 * e**2), 0).sum(1)

        return np.log(mass(ap.PEAK[h]) / mass(0))

    assert (ratio(np.arange(n)) > 2).all() and (ratio(np.arange(len(ids))) > 2).all()
    order_masks = []
    details = []
    bank = []
    old = []
    full = []
    for j, key in enumerate(late_transfer.PANELS):
        fold, raw, stages, refs = extra.source(key, x, y, g, ids)
        v = stages[-1]
        inner2 = extra.refits(None, key, x, y, g, ids, fold, raw)
        b, alt = extra.decisions(fold, stages, inner2, refs["ranked"])
        cuts = choose(graphs, n, fold)
        _, mask = propose(cuts, refs["ranked"], refs["global_pair"], refs["regional"], v)
        equal(int(y[mask[0]].sum()), prior["results"]["aligned"]["fixed_harmed"][0][j])
        equal(int((1 - y[mask[0]]).sum()), prior["results"]["aligned"]["fixed_harmed"][1][j])
        accepted = mask[0] & (b < 0.5)
        mars = accepted & x.HomePlanet.eq("Mars").fillna(False).to_numpy(bool)[:n]
        extra_yes = alt["relaxed"]["main"] >= 0.5
        bills = np.full(n, np.nan)
        for k in np.unique(fold):
            t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
            bills[q] = independent(t, q)[q]
            bank.append(ratio(t))
        assert np.isfinite(bills[accepted]).all()
        subsets = np.stack(
            (
                accepted,
                mars,
                mars & extra_yes,
                mars & ~extra_yes,
                mars & mask[1],
                mars & (bills >= 0),
                mars & ((inner2[:, 2] >= 0.5).sum(0) >= 4),
            )
        )
        order_masks.append(subsets)
        old.append(b)
        full.append(v)
    pred = np.stack(order_masks, axis=1)
    old = np.stack(old)
    full = np.stack(full)
    alt = np.where(pred, full, old)
    stats = calibration_average.uncertainty(g[:n], y, old, alt)
    for m, metric, name in zip(
        pred,
        stats,
        ("remaining", "mars", "mars_relaxed", "mars_other", "mars_train", "mars_anchor", "mars_refits"),
        strict=True,
    ):
        row = dict(
            name=name,
            fixed=(m & (y == 1)).sum(1).tolist(),
            harmed=(m & (y == 0)).sum(1).tolist(),
            unique=int(m.any(0).sum()),
            net=metric[0].tolist(),
            log_gain=metric[1].tolist(),
        )
        print(row, flush=True)
        details.append(row)
    chk = dict(
        shift_bank_folds=len(bank),
        shift_support=(np.stack(bank) > 2).sum(0).tolist(),
        refits=(inner[:, 2, selected] >= 0.5).sum(0).tolist(),
        anchor=np.round(1 / (1 + np.exp(-anchor)), 4).tolist(),
        common_relaxed=int((relaxed[selected] >= 0.5).sum()),
        anchor_positive=int((anchor >= 0).sum()),
    )
    print(chk)
    result = dict(
        protocol="9754a2c5",
        rows=details,
        test=chk,
        order=["mean", "lower", "upper"],
        panels=late_transfer.PANELS,
        limits="The original ensemble cannot be reconstructed for every training row. Unanimous raw models and acceptance rules are matched. Six splits reuse outcomes. Other price models share the same data.",
    )
    (REPORT / "aligned_remaining.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    with threadpool_limits(1):
        if parser.parse_args().audit:
            audit()
        else:
            run()
