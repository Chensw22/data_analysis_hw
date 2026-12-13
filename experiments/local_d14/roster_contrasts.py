"""Cross-fit corrections with booking-held training residuals and no in-fold outcomes."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.earth_d14.worker import load_manifest, FEES
from experiments.local_d14.evaluate import odds, compare, ART, REPORT, ROOT, sha256
from experiments.local_d14.complete import CACHE, stats
from experiments.local_d14.cabin_recovery import partitions, references, align
from experiments.local_d14.small_charges import export
from experiments.roster_cells_d14.worker import profiles
from experiments.zone_d14.assess import paired
from experiments.local_d14.adult_age import align as teachers
from experiments.local_d14.shortlist import archive
from online_iteration_d11 import freeze

SCORES = CACHE / "inner_trees.npz"


def load():
    x, y, g, ids = load_manifest()

    refs, common = references(y, g, ids)
    if not SCORES.exists():
        inner = {}
        for i, (k, t, q, h) in enumerate(teachers(x, y, g, ids)):
            inner[f"train{i}"] = h[t]
            inner[f"t{i}"] = t
            inner[f"q{i}"] = q
            inner[f"k{i}"] = k
        np.savez_compressed(SCORES, ids=ids, y=y, group=g, **inner)
    blocks = []
    with np.load(SCORES) as z:
        for k, b in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], b)
        expected = {(k, q[0]): (t, q) for k, t, q in partitions(y, g)}
        for i in range(len(expected)):
            key = str(z[f"k{i}"])
            t, q = z[f"t{i}"], z[f"q{i}"]
            train, query = expected.pop((key, q[0]))
            np.testing.assert_array_equal(t, train)
            np.testing.assert_array_equal(q, query)
            p = z[f"train{i}"]
            assert len(p) == len(t) and np.all((p > 0) & (p < 1))
            blocks.append((key, t, q, y[t] - p, p * (1 - p)))
    return x, y, g, ids, refs, common, blocks


def budgets(x, g, c):
    value = x[FEES].to_numpy(float)
    total = value.sum(axis=1)
    count = (value > 0).sum(1)
    home = np.where(c < 2, 0, np.where(c == 2, 1, -1))
    receipt = (home >= 0) & (total > 0) & np.isfinite(total)
    return total, count, home, receipt


def isolated(amount, home, groups, pool, radius=0, shift=0, reference=None):
    """Exclude all passengers in the same booking, including the query."""
    hits = np.zeros(len(groups), bool)
    for k in (0, 1):
        ask = np.flatnonzero(pool & (home == k))
        refs = ask if reference is None else ask[reference[ask]]
        refs = refs[np.argsort(amount[refs])]
        idx = np.searchsorted(amount[refs], amount[ask] + shift - radius)
        stop = np.searchsorted(amount[refs], amount[ask] + shift + radius, side="right")
        for i in range(int((stop - idx).max(initial=0))):
            loc = np.flatnonzero(idx + i < stop)
            hits[ask[loc]] |= groups[ask[loc]] != groups[refs[idx[loc] + i]]
    return pool & ~hits


def receipt_features(x, g, c, offset=0.5, shift=0, ref=None):
    total, count, home, receipt = budgets(x, g, c)
    adjusted = total + count * offset
    single = x.BookingSize.eq(1).to_numpy()
    high = isolated(adjusted, home, g, receipt, 1, shift, ref) & (total >= 1000)
    unique = isolated(adjusted, home, g, receipt, 0, shift, ref) & single & (home == 0)
    return high, unique


def last_names(ids, g, cell):
    name = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=["Name", "PassengerId"])
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, name.PassengerId)
    surname = name.Name.str.split().str[-1]
    keep = np.flatnonzero((cell == 4) & surname.notna().to_numpy())
    frame = pd.DataFrame(dict(booking=g[keep], surname=surname.to_numpy()[keep]))
    i = keep[frame.duplicated(keep=False).to_numpy()]
    _, code = np.unique(
        frame.loc[frame.duplicated(keep=False)].groupby(["booking", "surname"]).ngroup(), return_inverse=True
    )
    order = np.argsort(code, kind="stable")
    assert np.all((np.diff(code[order]) != 0) | (ids[i[order[1:]]] > ids[i[order[:-1]]]))
    counts = np.bincount(code)
    z = np.zeros(len(g))
    z[i] = -1.0
    z[i[order[np.cumsum(counts) - 1]]] = 1.0
    return z, i, code


def signals(z, blocks, n, penalty):
    z = np.asarray(z, dtype=float)
    panels = {}
    for key, t, q, grad, w in blocks:
        field = panels.setdefault(key, np.full(z.shape, np.nan))
        b = (z[..., t] @ grad) / (penalty + (z[..., t] ** 2) @ w)
        field[..., q] = z[..., q] * b[..., None]
    return align(panels, n), panels["full"][..., n:]


def combine(a, b, method):
    return {k: method(a[0][k], b[0][k]) for k in a[0]}, method(a[1], b[1])


def single(parts, k):
    return {key: d[k] for key, d in parts[0].items()}, parts[1][k]


def score(y, refs, pair):
    rows = {}
    n = len(y)
    for key, d in pair[0].items():
        b = refs[key]
        keep = np.isfinite(b[:n])
        np.testing.assert_array_equal(np.isfinite(d), keep)
        row = compare(y, b, d, np.flatnonzero(keep))
        rows[key] = [row["net"], row["log_gain"]]
    return rows


def probes(x, g, c, y, refs, blocks):
    n = len(y)
    summary = {}
    for shift in (-16, -12, -8, -4, 4, 8, 12, 16):
        alt = signals(receipt_features(x, g, c, shift=shift), blocks, n, 8)
        summary[f"displace_{shift}"] = score(y, refs, combine(single(alt, 0), single(alt, 1), np.maximum))
    for offset in (0, 0.25, 0.75, 1):
        alt = signals(receipt_features(x, g, c, offset), blocks, n, 8)
        summary[f"round_{offset}"] = score(y, refs, combine(single(alt, 0), single(alt, 1), np.maximum))
    for mode in ("labeled_only", "train_only"):
        # Rebuild the entire neighbor index when each outer query is held out.
        d = {}
        for key, t, q, grad, w in blocks:
            lookup = np.arange(len(g)) < n
            if mode == "train_only":
                lookup[:n] = False
                lookup[t] = True
            z = np.array(receipt_features(x, g, c, ref=lookup), float)
            beta = (z[:, t] @ grad) / (8 + z[:, t] @ w)
            v = d.setdefault(key, np.full(len(g), np.nan))
            v[q] = np.max(z[:, q] * beta[:, None], axis=0)
        summary[mode] = score(y, refs, (align(d, n), d["full"][n:]))
    return summary


def randomization(x, g, c, y, refs, blocks, high, solo, index, code, expected):
    # Use the same assignments in all validation folds. Fit the coefficients
    # again at each draw, holding the inner tree probabilities fixed.
    n = len(y)
    total, count, home, pool = budgets(x, g, c)
    alone = x.BookingSize.eq(1).to_numpy()
    test = pool & (((home == 0) & alone) | (total >= 1000))
    r = np.flatnonzero(test[:n])
    stratum = 1000 * c[r] + 100 * alone[r] + 10 * np.minimum(total[r] // 500, 5) + np.minimum(count[r], 4)
    baseline = 2 * high[r].astype(int) + solo[r]
    assert np.sum(baseline != 0) == (high[:n] | solo[:n]).sum()
    rng = np.random.default_rng(20261221)
    states = np.tile(baseline.astype(np.int8), (1000, 1))
    for level in np.unique(stratum):
        j = np.flatnonzero(stratum == level)
        states[:, j] = rng.permuted(states[:, j], axis=1)
    states[0] = baseline
    order = np.argsort(code, kind="stable")
    counts = np.bincount(code)
    draw = np.random.default_rng(20261217).random((1000, len(counts)))
    draw[0] = 0
    last = order[np.cumsum(counts) - 1 - (draw * counts).astype(int)]
    name = np.full((1000, len(index)), -1, dtype=np.int8)
    name[np.arange(len(name))[:, None], last] = 1
    chunks = {"rare": {}, "last": {}}
    for label, ix, z in (("rare", r, states), ("last", index[index < n], name[:, index < n])):
        inv = np.full(len(g), -1)
        inv[ix] = np.arange(len(ix))
        for batch in np.array_split(z, 16):
            panels = {}
            for key, t, q, grad, w in blocks:
                if key not in ("fresh", "alt", "third"):
                    continue
                t0 = inv[t]
                q0 = inv[q]
                keep = t0 >= 0
                loc = t0[keep]
                ask = q0[q0 >= 0]
                candidates = []
                for design in (batch > 1, batch % 2 == 1) if label == "rare" else (batch,):
                    v = design[:, loc].astype(float)
                    beta = (v @ grad[keep]) / ((8 if label == "rare" else 16) + (v * v) @ w[keep])
                    candidates.append(beta[:, None] * design[:, ask])
                dest = panels.setdefault(key, np.full(batch.shape, np.nan))
                dest[:, ask] = np.maximum.reduce(candidates)
            for key, d in dict(
                mixed=(panels["fresh"] + panels["alt"]) / 2, aligned=panels["fresh"], third=panels["third"]
            ).items():
                assert np.isfinite(d).all()
                eta = odds(refs[key][ix])
                sign = np.where(y[ix], -1, 1)
                diff = ((eta + d >= 0) == y[ix]).sum(1) - ((eta >= 0) == y[ix]).sum()
                ll = np.logaddexp(0, sign * eta).sum() - np.logaddexp(0, sign * (eta + d)).sum(1)
                chunks[label].setdefault(key, []).append(np.c_[diff, np.round(ll, 3)])
    report = {}
    for label, panels in chunks.items():
        hits = {}
        for key, values in panels.items():
            a = np.vstack(values)
            np.testing.assert_array_equal(a[0], expected[label][key])
            hits[key] = a[1:] >= a[0]
        report[label] = {k: v.sum(0).tolist() for k, v in hits.items()}
        report[label]["all_three"] = np.logical_and.reduce(list(hits.values())).sum(0).tolist()
    return report


def evaluate(y, g, refs, common, pair):
    n = len(y)
    results = {}
    for k, b in refs.items():
        delta = pair[0][k]
        ok = np.isfinite(b[:n])
        stat = compare(y, b, delta, np.flatnonzero(ok))
        stat["rows"] = int(ok.sum())
        stat["orders"] = paired(g, y, b[:n], delta)
        stat["common"] = compare(y, b, delta, np.flatnonzero(ok & common))
        if k in ("mixed", "aligned", "third", "block", "repeat", "macro"):
            pred = expit(odds(b) + np.r_[delta, pair[1]])
            stat.update(stats(y, g, b, pred))
        results[k] = stat
    return results


def release(key, ids, y, refs, pair, results, prior, earlier):
    n = len(y)
    parent = refs["legacy"][n:]
    new = pair[1]
    b = parent >= 0.5
    label = odds(parent) + new >= 0
    flips = label != b
    info = dict(
        changed=int(flips.sum()),
        nearest_submitted=min(int(np.sum(label != v)) for v in prior.values()),
        overlap={k: int(np.sum(flips & (b != v))) for k, v in earlier.items()},
        outside_earlier=int(np.sum(flips & ~np.any(np.stack(list(earlier.values())) != b, axis=0))),
    )
    assert not any(np.array_equal(label, v) for v in [*earlier.values(), *prior.values()])
    if all(r["net"] > 0 and r["log_gain"] > 0 for r in results.values()):
        evidence = dict(
            reference="59789584",
            exploratory=True,
            method="Use the larger of two corrected-budget rarity shifts, computed without labels on all complete Earth/Mars receipts."
            + (
                " Also use the last registered unbilled Earth passenger in each multi-person surname subgroup."
                if key == "joint"
                else ""
            ),
            sources={
                str(path.relative_to(ROOT)): sha256(path)
                for path in (SCORES, ART / "local_d14/reference.npz")
            },
            validation={
                k: {f: r[f] for f in ("rows", "fixed", "harmed", "net", "log_gain")}
                for k, r in results.items()
            },
            details="reports/local_d14/roster_contrasts.json",
        )
        packet = dict(
            parent=parent,
            ids=ids[n:],
            old=np.full(len(parent), 0.5),
            new=expit(new),
            weight=1.0,
            recipe="increment",
        )
        proposal = freeze("roster_" + key, packet, evidence, batch="d14")
        np.testing.assert_array_equal(pd.read_csv(ART / proposal / "submission.csv").Transported, label)
        info["proposal"] = proposal
    return info


def run():
    x, y, g, ids, refs, common, blocks = load()
    n = len(y)
    c = profiles(x, g)[0]
    high, unique = receipt_features(x, g, c)
    last, index, code = last_names(ids, g, c)
    assert not np.any((high | unique) & (last != 0))
    report = dict(
        protocol="On complete positive-spend receipts, use observed sum plus half the number of positive amounts. Compare only across different bookings of the same inferred planet. A: Earth or Mars sum at least 1000 with no adjusted sum within one unit. B: Earth singletons with no identical adjusted sum. Fit each with penalty 8 on three-fold inner CatBoost residuals, take the larger adjustment. The reference population includes unlabeled test receipts. Separately, on nonpositive-spend Earth rows with a recorded surname, use +1 for the last registered member, -1 for the rest within each booking and surname subgroup of size at least two. Penalty 16. The signals do not intersect.",
        limits="After screening many amount, window, group and order definitions on reused labels. Legacy omits 161 and has indirect cross-partition calibration exposure. Reordering diagnostics condition on the chosen signals only. Results are development comparisons. The test roster is used without outcomes. No uploads.",
        score_fields=["net", "log_gain"],
        thresholds={},
        counts={},
        validation={},
        alternatives={},
        scheduling_policy="reports/online_iteration_d14/authorization.json",
    )
    for name, m in dict(
        high=high, unique=unique, overlap=high & unique, either=high | unique, last=last != 0
    ).items():
        r = m[:n]
        report["counts"][name] = dict(
            train=int(r.sum()),
            orders=len(np.unique(g[:n][r])),
            test=int(m[n:].sum()),
            common=int(np.sum(common & r)),
            actual=int(y[r].sum()),
            expected_on_fourfold=round(float(refs["aligned"][:n][r].sum()), 3),
        )
    candidates = {}
    for pen in (4, 8, 16, 32):
        both = signals([high, unique, high | unique, last], blocks, n, pen)
        h, u, union, end = [single(both, j) for j in range(4)]
        rare = combine(h, u, np.maximum)
        report["thresholds"][pen] = dict(rare=score(y, refs, rare), last=score(y, refs, end))
        if pen == 8:
            candidates.update(high=h, unique=u, rare=rare)
            report["alternatives"].update(
                union=score(y, refs, union), add=score(y, refs, combine(h, u, np.add))
            )
        elif pen == 16:
            candidates["last"] = end
    candidates["joint"] = combine(candidates["rare"], candidates["last"], np.add)
    for label, pair in candidates.items():
        results = evaluate(y, g, refs, common, pair)
        report["validation"][label] = results
        print(
            label, {k: (r["net"], r["log_gain"], r["common"]["net"]) for k, r in results.items()}, flush=True
        )
    report["alternatives"].update(probes(x, g, c, y, refs, blocks))
    report["permutations"] = dict(
        method="999 draws. Keep the two receipt flags paired, shuffled within route cell, singleton status, 500-unit total bin capped at 5 and positive item count capped at 4. Independently shuffle last position within booking and surname. Refit inner residual coefficients for every draw. Count draws reaching at least the observed net correct and log likelihood gain (rounded to 0.001).",
        seeds=[20261221, 20261217],
        counts=randomization(
            x,
            g,
            c,
            y,
            refs,
            blocks,
            high,
            unique,
            index,
            code,
            {k: score(y, refs, v) for k, v in candidates.items()},
        ),
    )
    print(report["permutations"]["counts"], flush=True)
    out = {}
    for k in ("mixed", "aligned", "third"):
        out[k] = expit(odds(refs[k]) + np.r_[candidates["joint"][0][k], candidates["joint"][1]])
        np.testing.assert_allclose(out[k][n:], out["mixed"][n:], atol=1e-12, rtol=0)
    report["test"] = export("roster_contrasts", ids[n:], out["mixed"][n:], refs["legacy"][n:] >= 0.5)
    np.savez_compressed(
        CACHE / "roster_contrasts.npz",
        ids=ids,
        y=y,
        group=g,
        chosen=out["mixed"],
        aligned=out["aligned"],
        third=out["third"],
        rare=candidates["rare"][1],
        last=candidates["last"][1],
    )
    prior = archive(ids[n:])
    earlier = {}
    for file in [
        *sorted((ART / "local_d14/shortlist").glob("*.csv")),
        *(
            ART / f"proposal_d14_{k}/submission.csv"
            for k in ("age_band", "itinerary_paid_up", "itinerary_joint")
        ),
    ]:
        f = pd.read_csv(file)
        np.testing.assert_array_equal(f.PassengerId, ids[n:])
        earlier[file.parent.name if file.stem == "submission" else file.stem] = f.Transported.to_numpy()
    assert len(earlier) == 23
    report["backups"] = {}
    for name in ("rare", "joint"):
        report["backups"][name] = release(
            name, ids, y, refs, candidates[name], report["validation"][name], prior, earlier
        )
    (REPORT / "roster_contrasts.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
