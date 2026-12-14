"""Compare the order-number gaps of consecutive cabins, using the opposite side as validation."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_fares as jf, restored_neighbors as rn
from experiments.local_d15 import stage_calibration as sc

cv = sc.cv

PROTOCOL = "6d4d6a7f"
SEED = 20270217
NAMES = ("next", "previous", "difference", "second", "occupancy_interaction")


def lanes():
    x, g, ids = jf.roster()
    fixed, exact = rn.recover(x, ids)
    assert exact.sum() == 234 and "Transported" not in fixed
    area = fixed[["Deck", "Side", "CabinNumber"]].copy()
    solo = np.bincount(g)[g] == 1
    area["flag"] = solo & ~(x[jf.FEES].to_numpy(float) > 0).any(1)
    area["order"] = g
    results = {}
    for (deck, side), section in area.groupby(["Deck", "Side"]):
        if deck not in "ABCDEFG":
            continue
        assert section.groupby("CabinNumber").order.nunique().max() == 1
        rows = section.sort_values("CabinNumber").drop_duplicates("CabinNumber")
        cabin = rows.CabinNumber.to_numpy(int)
        group = rows.order.to_numpy(int)
        assert np.all(np.diff(group) > 0)
        results[deck, side] = (rows.index.to_numpy(), cabin, group, rows.flag.to_numpy(float))
    return ids, results


def interval(lane, lag):
    rows, cab, g, flag = lane
    j = np.searchsorted(cab, cab + lag)
    ok = cab[j.clip(max=len(cab) - 1)] == cab + lag
    i = np.flatnonzero(ok)
    return i, np.log(abs(g[j[i]] - g[i]))


def compare(data):
    results = []
    for train, test in (data, data[::-1]):
        x, y = train
        a, b = test
        w = np.array([logit(y.mean()), 0.0])
        X = np.column_stack([np.ones(len(x)), x])
        prior = w[0]
        for _ in range(10):
            p = expit(X @ w)
            w += np.linalg.solve((X.T * (p * (1 - p))) @ X, X.T @ (y - p))
        assert np.linalg.norm(X.T @ (y - expit(X @ w))) < 1e-7
        eta = w[0] + w[1] * a
        gain = float(np.sum(b * (eta - prior) + np.logaddexp(0, prior) - np.logaddexp(0, eta)))
        results.append(
            dict(
                query=len(a),
                log_gain=round(gain, 6),
                slope=round(float(w[1]), 6),
                net=int(np.sum((eta >= 0) == b) - np.sum((prior >= 0) == b)),
            )
        )
    return results


def shifted(lane, lag, shifts):
    label = lane[-1]
    rows, x = interval(lane, lag)
    m = len(label)
    lookup = np.zeros((2, m))
    lookup[0, rows] = 1.0
    lookup[1, rows] = x
    val = np.fft.irfft(np.fft.rfft(lookup) * np.fft.rfft(label).conj(), n=m)[:, shifts]
    for k in (0, 1, 2, 17, 998):
        alt = np.roll(label, shifts[k])[rows]
        np.testing.assert_allclose(val[:, k], [alt.sum(), alt @ x], atol=1e-9, rtol=0)
    return np.array([len(rows), x.sum(), x @ x]), val, (x, label[rows])


def visible(lanes):
    rng = np.random.default_rng(SEED)
    sims = []
    checks = {}
    for deck in "ABCDEFG":
        both = [lanes[deck, s] for s in ("P", "S")]
        draws = [np.r_[0, rng.integers(len(row[-1]), size=999)] for row in both]
        for gap in (*range(1, 6), *range(-1, -6, -1)):
            info, pairs, xy = zip(
                *(shifted(lane, gap, shift) for lane, shift in zip(both, draws, strict=True)), strict=True
            )
            count, sx, sxx = np.sum(info, axis=0)
            sy, sxy = np.sum(pairs, axis=0)
            score = (
                np.sqrt(count)
                * (sxy - sy * sx / count)
                / np.sqrt((sxx - sx * sx / count) * (sy - sy * sy / count))
            )
            xx, yy = map(np.concatenate, zip(*xy, strict=True))
            np.testing.assert_allclose(
                score[0], np.corrcoef(xx, yy)[0, 1] * np.sqrt(len(xx)), rtol=0, atol=1e-8
            )
            sims.append(abs(score))
            if deck == "G" and gap in (1, -1, 2):
                checks[str(gap)] = dict(z=round(float(score[0]), 6), cross_side=compare(xy))
                if gap == 1:
                    target = abs(score)
    sims = np.stack(sims)
    assert sims.shape == (70, 1000) and np.isfinite(sims).all()
    largest = sims.max(0)
    return dict(
        details=checks,
        order=["P_to_S", "S_to_P"],
        seed=SEED,
        tests=len(sims),
        unadjusted=float((target >= target[0] - 1e-8).mean()),
        adjusted=float((largest >= target[0] - 1e-8).mean()),
        max_threshold=float(np.quantile(largest[1:], 0.95)),
        pass_visible=all(r["log_gain"] > 0 for r in checks["1"]["cross_side"]),
    )


def inputs(lanes, x, g):
    raw = np.zeros((3, len(g)))
    adjacent = np.zeros(len(g))
    for s in ("P", "S"):
        lane = lanes["G", s]
        rows, cab, _, flag = lane
        for vec, lag in zip(raw, (1, -1, 2), strict=True):
            i, gaps = interval(lane, lag)
            vec[rows[i]] = (gaps.mean() - gaps) / gaps.std()
        adjacent[rows] = np.isin(cab + 1, cab[flag > 0]).astype(float) + np.isin(cab - 1, cab[flag > 0])
    mask = (
        (cv.at.profiles(x, g)[0] == 4)
        & x.Deck.eq("G").fillna(False).to_numpy(bool)
        & (np.bincount(g)[g] == 1)
    )
    a, b, c = raw
    return np.stack([a, b, (a - b) / 2, c, a * adjacent]) * mask, mask


def outcome(x, y, g, ids, field, eligible):
    fold, final, _, _ = sc.inputs(y, g, ids)
    n = len(y)
    fits = []
    details = {}
    for count, base in zip((6, 12), final[1:], strict=True):
        f = fold % count
        out = np.tile(base, (len(field), 1))
        params = []
        for k, (t, q, teacher) in enumerate(rn.signed_tariff.teachers("new", x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            beta = (field[:, t] @ (y[t] - teacher)) / (16 + field[:, t] ** 2 @ (teacher * (1 - teacher)))
            j = q[eligible[q]]
            out[:, j] = expit(logit(base[j]) + beta[:, None] * field[:, j])
            params.append(beta[0])
        cv.equal(out[:, ~eligible[:n]], np.broadcast_to(base[~eligible[:n]], out[:, ~eligible[:n]].shape))
        fits.append((base, out))
        details[str(count)] = dict(
            coefficients=np.round(params, 7).tolist(),
            correct=((out >= 0.5) == y).sum(1).tolist(),
            baseline=int(((base >= 0.5) == y).sum()),
        )
    stats, passed = cv.up.sleep_propensity.assess(y, g, fits, NAMES)
    entry = stats["next"]
    ok = bool(
        passed
        and min(entry["by_split_log_gain"]) > 0
        and all(d["correct"][0] > d["baseline"] for d in details.values())
    )
    return dict(
        order=["mean", "lower", "upper"],
        names=NAMES,
        train=int(eligible[:n].sum()),
        test=int(eligible[n:].sum()),
        details=details,
        stats=stats,
        pass_outcomes=ok,
    )


def run():
    ids, entries = lanes()
    test = visible(entries)
    print(test, flush=True)
    report = dict(
        protocol=PROTOCOL,
        auxiliary=test,
        advance=False,
        limits="Visible lag effects were inspected earlier. The max statistic covers seven decks and ten signed distances, not all prior choices. Both outcome panels use the same development roster.",
    )
    if test["pass_visible"]:
        x, y, g, idx = bundle = cv.b.load_manifest()
        cv.equal(ids, idx)
        term, eligible = inputs(entries, x, g)
        results = outcome(*bundle, term, eligible)
        report.update(outcome=results, advance=results["pass_outcomes"] and test["adjusted"] <= 0.05)
        print(results["details"], report["advance"], flush=True)
    (cv.REPORT / "booking_gaps.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
