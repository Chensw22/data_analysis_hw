"""Isolate the incremental Earth-payer base model in a historical voting ensemble."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import binary_vote, booking3, booking3_eval, extra_transfer, late_stable, same_vote
from experiments.local_d14.roster_contrasts import ART, CACHE, REPORT, odds, profiles

equal = np.testing.assert_array_equal


def local(tag, t, q, y, g, ids, cell):
    with np.load(ART / "roster_cells_d14" / (tag + ".npz")) as z:
        assert not np.intersect1d(g[t], g[q]).size
        for key, value in dict(
            t=t, q=q, labels=y[t], ids=ids[q], cell=cell[q], train_cell=cell[t], weights=booking3.WEIGHT
        ).items():
            equal(z[key], value)
        return z["pred"]


def updates(raw, use, control=None):
    a = (raw[0] + raw[1]) / 2

    def change(p):
        return odds(np.where(use, (a + p) / 2, a)) - odds(a)

    d = change(raw[2])
    assert np.isfinite(d).all() and not d[~use].any()
    result = dict(main=d, half=0.5 * d)
    if control is not None:
        baseline = change(control)
        result.update(original=baseline, features=d - baseline)
    return result


def shifted(parent, best, d):
    retain = ((parent >= 0.5) != (best >= 0.5)) | (d == 0)
    return np.where(retain, best, expit(odds(best) + d))


def report(group, y, g, fold, best, values):
    results = {}
    for key, p in values.items():
        r = booking3_eval.summary(y, g, fold, best, p)
        results[key] = {k: r[k] for k in ("fixed", "harmed", "net", "by_fold", "log_gain")}
        results[key]["order_interval"] = r["orders"]["interval"]
        if key == "main":
            print(
                group, r["fixed"], r["harmed"], r["net"], r["by_fold"], r["log_gain"], r["orders"]["interval"]
            )
    return results


def test(x, y, g, ids, cell):
    n = len(y)
    t, q = np.arange(n), np.arange(n, len(ids))
    f, raw, s, refs = extra_transfer.source("test", x, y, g, ids)
    prior = refs["official"]
    order, best = late_stable.scored()
    equal(order, ids[q])
    control, table = local("full", t, q, y, g, ids, cell)
    equal(table, raw[2])
    use = cell[q] < 2
    deltas = updates(raw, use, control)
    counts = {}
    for key, d in deltas.items():
        new = shifted(prior, best, d)
        diff = (new >= 0.5) != (best >= 0.5)
        assert not (diff & ~use).any()
        counts[key] = dict(changes=int(diff.sum()), up=int(np.sum(diff & (new >= 0.5))))
    changed = (shifted(prior, best, deltas["main"]) >= 0.5) != (best >= 0.5)
    assert changed.sum() == 18 and counts["half"]["changes"] == 8
    results = []
    for j in range(4):
        with np.load(CACHE / "aligned.npz") as z:
            equal(z["ids"], ids)
            train = np.flatnonzero((z["folds"][:n] != j) & (cell[:n] < 2))
        table = local(f"earth_reduced{j}", train, q[use], y, g, ids, cell)[0]
        alternate = raw[2].copy()
        alternate[use] = table
        d = updates([raw[0], raw[1], alternate], use)["main"]
        p = shifted(prior, best, d)
        results.append((p[changed] >= 0.5) != (best[changed] >= 0.5))
    counts["reduced_agreement"] = np.bincount(np.sum(results, axis=0), minlength=5).tolist()
    print("test", counts)
    return counts


def matched(x, y, g, ids, cell):
    rows = []
    folds = []
    bank = {}
    for j in range(5):
        tag = f"fold{j}"
        t, q = same_vote.get_rows(tag)
        eta, raw, tab = same_vote.layers(tag, ids, y, t, q)
        base, table = local(tag, t, q, y, g, ids, cell)
        equal(table, raw[2])
        deltas = updates(raw, cell[q] < 2, base)
        with np.load(CACHE / f"same_vote_{tag}.npz") as z:
            for key, value in dict(q=q, t=t, ids=ids[q], raw=raw, labels=y[t]).items():
                equal(z[key], value)
            stages, refit, tree = z["stages"], z["inner"], z["tree"]
            np.testing.assert_allclose(
                odds(z["ranked"]) - odds(raw[:2].mean(0)), deltas["main"], rtol=0, atol=1e-11
            )
        f = np.full(len(q), j)
        rows.append(q)
        folds.append(f)
        for key, v in dict(main=tree.mean(0), tabicl=tab, combined=(tree.sum(0) + tab) / 3).items():
            parent = same_vote.reference(eta, v >= 0.5)
            best = extra_transfer.decisions(f, stages, refit, parent)[0]
            frames = bank.setdefault(key, {})
            frames.setdefault("best", []).append(best)
            for name, d in deltas.items():
                frames.setdefault(name, []).append(shifted(parent, best, d))
    q = np.concatenate(rows)
    assert len(np.unique(q)) == len(q) == 8532
    out = {}
    for k, b in bank.items():
        data = {name: np.concatenate(a) for name, a in b.items()}
        best = data.pop("best")
        out[k] = report(k, y[q], g[q], np.concatenate(folds), best, data)
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    result = dict(
        protocol="2fbf036d",
        reference="59849904",
        test=test(x, y, g, ids, cell),
        matched=matched(x, y, g, ids, cell),
        panels={},
        limits="Multiple reuses of development outcomes. The same-vote replay covers 8532 passengers, the other proxies cover 8693. No true historical vote on validation orders.",
    )
    for key in extra_transfer.KEYS:
        f, raw, s, refs = extra_transfer.source(key, x, y, g, ids)
        inner = extra_transfer.refits(None, key, x, y, g, ids, f, raw)
        _, _, parent = next(binary_vote.arms(key, None, g, y, ids, f, raw, refs))
        best = extra_transfer.decisions(f, s, inner, parent)[0]
        control = None
        if key == "aligned":
            control = np.full(n, np.nan)
            for j in range(4):
                t, q = np.flatnonzero(f != j), np.flatnonzero(f == j)
                base, table = local(f"fresh{j}", t, q, y, g, ids, cell)
                equal(table, raw[2][q])
                control[q] = base
        ds = updates(raw, cell[:n] < 2, control)
        np.testing.assert_allclose(
            odds(refs["ranked"]) - odds((raw[0] + raw[1]) / 2), ds["main"], atol=1e-11, rtol=0
        )
        result["panels"][key] = report(
            key, y, g[:n], f, best, {k: shifted(parent, best, d) for k, d in ds.items()}
        )
    (REPORT / "payer_increment.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
