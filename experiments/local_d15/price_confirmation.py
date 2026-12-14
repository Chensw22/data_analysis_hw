"""Check paid-only corrections with a second model excluding entire nearby price bands."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14 import excluded_price, four_choice
from experiments.local_d15 import linear_location as lin
from experiments.local_d15.linear_location import cv

ARMS = ("agreed", "direct", "held")


def splitters(x, g, y, ids):
    pay, _, arrays = lin.design(x, g, ids)
    ix = np.arange(len(pay))
    cell = cv.at.profiles(x, g)[0]
    band = excluded_price.bands(x)
    code = np.floor(band[pay]).astype(int) % 4
    omit = []
    for k in range(4):
        around = (cell < 3) & (np.mod(band - k + 0.15, 4) < 1.3)
        omit.append(np.isin(g[pay], g[around]))
    blank = np.array([], int)

    def forecast(t, q):
        assert pay[t].max() < len(y) and not np.intersect1d(g[pay[t]], g[pay[q]]).size

        def model(a, b):
            return lin.fit(a, b, blank, arrays, y[pay[a]], y[blank], "separate")[0]

        direct = model(t, q)
        held = np.full(len(q), np.nan)
        distances = []
        for k in range(4):
            keep = t[~omit[k][t]]
            at = code[q] == k
            ask = q[at]
            if len(ask) == 0:
                continue
            ref = np.sort(band[pay[keep]])
            b = band[pay[ask]]
            j = np.searchsorted(ref, b)
            for idx in (j - 1, j):
                distances.append(abs(ref[idx.clip(0, len(ref) - 1)] - b).min())
            held[at] = model(keep, ask)
        assert np.isfinite(held).all() and min(distances) >= 0.15 - 1e-10
        return np.stack([direct, held]), float(min(distances) * np.log(1.02))

    return pay, ix[pay < len(y)], ix[pay >= len(y)], np.floor(band[pay]).astype(int), forecast


def mix(p, alternatives):
    v = 0.75 * p + 0.25 * alternatives
    use = ((v >= 0.5) != (p >= 0.5)).all(axis=0)
    return np.vstack((np.where(use, v[0], p), v))


def evaluate(y, i, g, band, parts):
    pred = np.stack([a for a, _ in parts])
    stats = list(
        zip(
            *[
                cv.up.sleep_propensity.calibration_average.uncertainty(
                    idx, y[i], pred, np.stack([b for _, b in parts], axis=1)
                )
                for idx in [g[i], band]
            ],
            strict=True,
        )
    )
    results = {}
    for j, key in enumerate(ARMS):
        before = (pred >= 0.5) == y[i]
        after = (np.stack([b[j] for _, b in parts]) >= 0.5) == y[i]
        orders, prices = stats[j]
        results[key] = dict(
            order_interval=orders[0].tolist(),
            price_interval=prices[0].tolist(),
            log_gain=orders[1].tolist(),
            fixed=(after & ~before).sum(1).tolist(),
            harmed=(before & ~after).sum(1).tolist(),
        )
        print(key, results[key], flush=True)
    return results


def run():
    x, y, g, ids, base = cv.at.inputs()
    prior = json.loads((cv.REPORT / "linear_location.json").read_text())
    pay, t, q, band, forecast = splitters(x, g, y, ids)
    i = pay[t]
    gaps = []
    parts = []
    correct = []
    for key, f, p in lin.panels(y, g, ids, base):
        z = np.full((2, len(t)), np.nan)
        for k in np.unique(f):
            ask = t[f[i] == k]
            z[:, ask], gap = forecast(t[f[i] != k], ask)
            gaps.append(gap)
        assert np.isfinite(z).all()
        updates = mix(p[i], z)
        assert ((updates[1] >= 0.5) == y[i]).sum() == prior["totals"][key]["mixed"][1]
        parts.append((p[i], updates))
        correct.append(
            int(((p >= 0.5) == y).sum() + ((updates[0] >= 0.5) == y[i]).sum() - ((p[i] >= 0.5) == y[i]).sum())
        )
        print(key, correct[-1], flush=True)
    old = evaluate(y, i, g, band[t], parts[:-1])
    six = evaluate(y, i, g, band[t], parts[-1:])
    before = np.stack([(p >= 0.5) == y[i] for p, _ in parts])
    after = np.stack([(v[0] >= 0.5) == y[i] for _, v in parts])
    hard = (~before).all(0)
    easy = before.all(0)
    stable = dict(
        wrong=int(hard.sum()),
        right=int(easy.sum()),
        recovered=(after & hard).sum(1).tolist(),
        lost=(~after & easy).sum(1).tolist(),
        recovered_all=int((after.all(0) & hard).sum()),
        lost_all=int(((~after).all(0) & easy).sum()),
    )
    passed = (
        min(old["agreed"][k][1] for k in ("order_interval", "price_interval")) > 0
        and six["agreed"]["order_interval"][0] > 0
    )
    n = len(y)
    with np.load(cv.up.CACHE / "upward_prices.npz") as z:
        cv.equal(ids, z["ids"])
        p = z["aligned"][n:]
    official_ids, ref = four_choice.scored()
    cv.equal(ids[n:], official_ids)
    z, gap = forecast(t, q)
    gaps.append(gap)
    v = pay[q] - n
    proposal = np.tile(p, (len(ARMS), 1))
    proposal[:, v] = mix(p[v], z)
    changed = (proposal >= 0.5) != (p >= 0.5)
    best = ref >= 0.5
    test = dict(
        n=len(v),
        changes=changed.sum(1).tolist(),
        up=(changed & (p < 0.5)).sum(1).tolist(),
        already_best=(changed & ((p >= 0.5) != best)).sum(1).tolist(),
        difference_before=int(((p >= 0.5) != best).sum()),
        difference_after=((proposal >= 0.5) != best).sum(1).tolist(),
    )
    if passed:
        dest = cv.OUT / "price_confirmed.csv"
        pd.DataFrame(dict(PassengerId=ids[n:], Transported=proposal[0] >= 0.5)).to_csv(dest, index=False)
        check = pd.read_csv(dest)
        cv.equal(check.PassengerId.to_numpy(), ids[n:])
        cv.equal(check.Transported.to_numpy(), proposal[0] >= 0.5)
        test.update(cache=str(dest.relative_to(cv.b.ROOT)), sha256=cv.b.sha256(dest))
    result = dict(
        protocol="ae21e209",
        panels=(*cv.up.PANELS, "sixfold"),
        names=ARMS,
        order=["mean", "lower", "upper"],
        previous=old,
        sixfold=six,
        agreed_correct=correct,
        eligible_overlap=stable,
        min_log_distance=min(gaps),
        test=test,
        advance=bool(passed),
        limits="The additional price exclusion applies only to the second paid-only estimator. Both components exclude query bookings. These are reused development outcomes. Official decisions are compared only after prediction.",
    )
    print(stable, test, passed, flush=True)
    (cv.REPORT / "price_confirmation.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
