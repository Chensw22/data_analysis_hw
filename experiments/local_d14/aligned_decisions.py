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
        raw = [z[k][n:] for k in ("ranked", "global_pair", "regional")]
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


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
