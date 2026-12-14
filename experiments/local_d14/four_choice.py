"""Compare removing just the food gate, with and without a gap in training prices."""

import sys
import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import four_boundary as b, excluded_price as e
from experiments.local_d14.four_boundary import up, REPORT, m

ARM = b.ARMS.index("no_food")


def measure(x, y, g, ids, predict, reg, valid, held, prior):
    parts = []
    i = np.flatnonzero(valid[: len(y)])
    for k, key in enumerate(up.PANELS):
        j, p, use, out, _ = b.panel(key, x, y, g, ids, predict, reg, valid)
        up.equal(i, j)
        f, data = up.source(key, x, y, g, ids)
        refit = up.extra.refits(None, key, x, y, g, ids, f, data[2])[:, -1, i]
        inputs = m.labels(data, i)
        _, control = b.variants(inputs, refit, held[:2, i], *held[2:, i])
        extra = use[ARM] & ~use[0]
        z = up.selected(extra, y[i])
        for field, n in z.items():
            counts = prior["metrics"]
            assert n == counts["no_food"][field][k] - counts["original"][field][k]
        adjusted = np.where(control[0] >= 0.5, p[i], control[ARM])
        parts.append((p[i], np.stack([np.where(extra, out[ARM], p[i]), adjusted])))
    groups = np.floor(e.bands(x)[i]).astype(int)

    def score(block):
        return up.sleep_propensity.assess(y[i], block, parts, ("booking", "excluded"))[0]

    order = score(g[i])
    amount = score(groups)
    passed = all(min(order[k]["net"][1], order[k]["log_gain"][1], amount[k]["net"][1]) > 0 for k in order)
    return dict(by_order=order, by_amount=amount, passed=passed)


def held_history(x, y, g, ids, valid, scores):
    cell = m.profiles(x, g)[0]

    def evaluate(k):
        t, q = m.same_vote.get_rows(f"fold{k}")
        assert not np.intersect1d(g[t], g[q]).size
        mask = np.full(len(y), -1)
        mask[t] = y[t]
        eta, raw, _ = m.same_vote.layers(f"fold{k}", ids, mask, t, q)
        j = np.flatnonzero(valid[q])
        i = q[j]
        with np.load(m.CACHE / f"same_vote_fold{k}.npz") as z:
            for name, v in dict(t=t, q=q, ids=ids[q], labels=y[t], raw=raw).items():
                up.equal(z[name], v)
            flags = b.historical(eta, raw, z["stages"], z["inner"], scores[:2, i], *scores[2:, i], cell[q], j)
        extra = flags[:, ARM] & ~flags[:, 0]

        def bounds(u):
            delta = u * (2 * y[i].astype(int) - 1)
            return [int(delta.min(0).sum()), int(delta.max(0).sum())]

        return bounds(flags[:, 0]), bounds(extra)

    base, extra = zip(*(evaluate(k) for k in range(5)))
    saved = json.loads((REPORT / "excluded_price.json").read_text())
    assert list(base) == saved["matched"]["by_fold"]
    return dict(folds=extra, net=np.sum(extra, axis=0).tolist())


def test_case(x, y, g, ids, predict, reg, valid, prior):
    i, p, use, out, scores = b.panel("test", x, y, g, ids, predict, reg, valid)
    up.equal(ids[i[use[0]]], json.loads((REPORT / "four_vote.json").read_text())["test"]["ids"])
    extra = i[use[ARM] & ~use[0]]
    up.equal(ids[extra], prior["test"]["no_food"]["added"])
    assert len(extra) == 2 and not np.any(use[0] & ~use[ARM])
    return i, p, use, out, scores, extra


def run():
    prior = json.loads((REPORT / "four_boundary.json").read_text())
    assert prior["retain"] and not prior["expand"]
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, _ = m.u.setup(x, y, g, ids)
    held, _ = e.evaluate(x, y, g, ids, valid, predict)
    dev = measure(x, y, g, ids, predict, reg, valid, held, prior)
    hist = held_history(x, y, g, ids, valid, held)
    *_, extra = test_case(x, y, g, ids, predict, reg, valid, prior)
    test = e.summary(extra, held)
    expand = dev["passed"] and hist["net"][0] > 0 and bool((held[:, extra].mean(0) > 0.5).all())
    report = dict(
        protocol="60af9884",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        increment=dev,
        held_history=hist,
        held_test=test,
        chosen="no_food" if expand else "original",
        limits="Increment relative to the original gate only. Adaptive comparison on reused development data. The historical control fixes the continuous term and varies the legacy vote.",
    )
    print(hist, test, report["chosen"], flush=True)
    (REPORT / "four_choice.json").write_text(json.dumps(report, indent=2) + "\n")


def export():
    from online_iteration_d11 import freeze

    prior = json.loads((REPORT / "four_boundary.json").read_text())
    ref = json.loads((REPORT / "four_choice.json").read_text())
    assert ref["chosen"] == "no_food" and prior["retain"] and not prior["expand"]
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, _ = m.u.setup(x, y, g, ids)
    i, p, use, out, scores, _ = test_case(x, y, g, ids, predict, reg, valid, prior)
    n = len(y)
    idx = i - n
    after = p.copy()
    after[idx] = out[ARM]
    selected = use[ARM]
    _, data = up.source("test", x, y, g, ids)
    base, root, raw, paid, _ = data
    up.equal(p, base)
    checks = np.stack([root, *raw[:2], paid])[:, idx]
    up.equal((after >= 0.5) != (p >= 0.5), np.isin(np.arange(len(p)), idx[selected]))
    assert selected.sum() == 10 and (p[idx[selected]] < 0.5).all()
    assert ((p >= 0.5) != (root >= 0.5)).sum() == 24
    assert ((after >= 0.5) != (root >= 0.5)).sum() == 34
    packet = dict(
        ids=ids[n:],
        recipe="increment",
        weight=1.0,
        parent=p,
        old=p,
        new=after,
        rows=idx,
        checks=checks,
        scores=scores,
    )
    evidence = dict(
        reference="59849904",
        protocol="60af9884",
        rule="Keep five negative decisions (59789584, 59849904, global pair, regional, paid). When both regional price models, the two-deck process and the pooled model are all at least 0.60, use the mean of the four. Preserve all 24 earlier edits.",
        selected=ids[i[selected]].tolist(),
        predictors=["regional19", "regional21", "deck", "pooled"],
        changes=10,
        validation=prior["metrics"]["no_food"],
        historical_bounds=prior["historical"]["no_food"]["net"],
        support=[
            "reports/local_d14/" + k + ".json"
            for k in ("four_vote", "excluded_price", "four_boundary", "four_choice")
        ],
        limits=ref["limits"],
    )
    freeze("four_vote", packet, evidence, "d14")


def scored():
    """Recompute the test decisions from the stored predictors and the verified parent."""
    from online_iteration_d11 import replay
    from pathlib import Path
    import pandas as pd

    dest = Path(__file__).resolve().parents[2] / "artifacts/proposal_d14_four_vote"
    meta = json.loads((REPORT.parent / "proposal_d14_four_vote/manifest.json").read_text())
    packet = dest / "prediction_packet.npz"
    assert m.sha256(packet) == meta["model_sha256"] and m.sha256(dest / "submission.csv") == meta["sha256"]
    names, p = up.late_stable.scored()
    with np.load(packet) as z:
        up.equal(z["ids"], names)
        up.equal(z["parent"], p)
        j = z["rows"]
        prior = np.vstack([p[j], z["checks"]])
        use = np.all(prior < 0.5, axis=0) & np.all(z["scores"] >= 0.60, axis=0)
        assert use.sum() == 10
        expected = p.copy()
        expected[j[use]] = z["scores"][:, use].mean(0)
        result = replay(z)
        np.testing.assert_allclose(expected, result, atol=1e-12, rtol=0)
    csv = pd.read_csv(dest / "submission.csv")
    up.equal(csv.PassengerId, names)
    up.equal(expected >= 0.5, csv.Transported)
    return names, result


if __name__ == "__main__":
    with threadpool_limits(1):
        export() if "--export" in sys.argv else run()
