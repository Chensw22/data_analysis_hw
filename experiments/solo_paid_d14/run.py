"""Conditional integer partitions for Earth solo payers with complete bills.

For each outcome, maximize the likelihood of the five integer amounts given
both their exact sum and number of positive services. The two retail fields
share an amount law, as do the other three. A generating polynomial sums all
feasible receipts, including those using a different set of services.
The parallel price-density analysis was added after inspecting the main
split. All comparisons are exploratory and reuse development labels.
"""

from itertools import combinations
from math import comb
import json
import resource

import numpy as np
import pandas as pd
from scipy.fft import irfft, next_fast_len, rfft
from scipy.optimize import minimize
from scipy.special import logsumexp
from threadpoolctl import threadpool_limits

from experiments.fmixed_d14.run import setup, fit_additive
from experiments.earth_d14.worker import TAGS, FEES, load_manifest, split, paying
from experiments.local_d14.evaluate import ART, compare, odds

OUT = ART / "solo_paid_d14"
PAIRS = np.asarray(list(combinations(range(5), 2)))
SIZES = (2, 3)


class Law:
    def __init__(self, limit):
        self.n = limit + 1
        self.length = next_fast_len(5 * limit + 1, real=True)
        levels = np.arange(self.n)
        logv = np.log(levels.clip(1))
        # Coarse relative amounts, with extra detail in the dominant price range.
        broad = np.exp(-0.5 * ((logv[:, None] - np.arange(10)) / 0.8) ** 2)
        detail = np.exp(-0.5 * ((logv[:, None] - np.arange(5.0, 8.25, 0.25)) / 0.19) ** 2)
        self.phi = np.c_[np.full(len(logv), 0.35), 0.42 * broad, 0.24 * detail]
        self.phi[0] = 0.0
        self.prior = (levels + 1.0) ** (-0.8)
        self.prior[0] = 0.0
        self.prior /= self.prior.sum()

    def partition(self, beta):
        w = self.prior[:, None] * np.exp(self.phi @ beta)
        a, b = rfft(w.T, n=self.length)
        u = [1.0, a, a * a]
        v = [1.0, b, b * b, b * b * b]
        # Coefficient of t^k in (1+t*A)^2 (1+t*B)^3 and both partials.
        poly = np.zeros((3, 6, len(a)), complex)
        for i in range(3):
            for j in range(4):
                c = comb(2, i) * comb(3, j)
                poly[0, i + j] += c * u[i] * v[j]
                if i:
                    poly[1, i + j] += c * i * u[i - 1] * v[j]
                if j:
                    poly[2, i + j] += c * j * u[i] * v[j - 1]
        z = irfft(poly[0], n=self.length)[:, : self.n]
        return w, z, poly[1:]

    def objective(self, fields, rows):
        amounts = fields[rows]
        totals = amounts.sum(1)
        counts = (amounts > 0).sum(1)
        frequencies = np.zeros((6, self.n))
        np.add.at(frequencies, (counts, totals), 1.0)
        used = frequencies > 0
        observed = np.stack([self.phi[amounts[:, s]].sum((0, 1)) for s in (slice(0, 2), slice(2, 5))], axis=1)

        def fn(vec):
            beta = vec.reshape(observed.shape)
            w, z, derivatives = self.partition(beta)
            assert np.all(z[used] > 0)
            loss = frequencies[used] @ np.log(z[used]) - np.sum(observed * beta) + 0.5 * vec @ vec
            # d loss / d w_j(v) is the correlation of frequencies/Z
            # with the coefficient table after removing a service j.
            ratios = np.divide(frequencies, z, out=np.zeros_like(z), where=used)
            correlation = np.einsum("kf,jkf->jf", rfft(ratios, n=self.length), derivatives.conj())
            dw = irfft(correlation, n=self.length)[:, : self.n].T
            grad = self.phi.T @ (w * dw) - observed + beta
            return loss, grad.ravel()

        return fn

    def fit(self, fields, rows):
        opt = minimize(
            self.objective(fields, rows),
            np.zeros(self.phi.shape[1] * 2),
            method="L-BFGS-B",
            jac=True,
            options={"ftol": 1e-9, "maxiter": 200},
        )
        assert opt.success, opt.message
        beta = opt.x.reshape(-1, 2)
        w, z, _ = self.partition(beta)
        family = []
        for j, m in enumerate(SIZES):
            p = rfft(w[:, j], n=self.length)
            family.append(
                irfft(np.stack([comb(m, i) * p**i for i in range(m + 1)]), n=self.length)[:, : self.n]
            )
        return self.phi @ beta, z, family

    def forecast(self, fit, amounts):
        values, z, family = fit
        # Positive price support is identical under both outcome hypotheses,
        # so the prior factors cancel in these two conditional density ratios.
        retail, other = values[amounts].transpose(2, 0, 1)
        assigned = retail[:, :2].sum(1) + other[:, 2:].sum(1)
        normalizer = z[(amounts > 0).sum(1), amounts.sum(1)]
        assert np.all(normalizer > 0)
        # Conditional on the sorted amounts, service assignment has just
        # ten choices of which two positions are retail. Duplicate values
        # contribute the same multiplicity to both hypotheses.
        allocation = (retail - other)[:, PAIRS].sum(2)
        identity = allocation[:, 0] - logsumexp(allocation, axis=1)
        # Condition further on both family subtotals, with either fixed
        # or latent numbers of active retail and personal services.
        sums = np.stack([a.sum(1) for a in (amounts[:, :2], amounts[:, 2:])])
        counts = np.stack([(a > 0).sum(1) for a in (amounts[:, :2], amounts[:, 2:])])
        exact = family[0][counts[0], sums[0]] * family[1][counts[1], sums[1]]
        group_norm = np.zeros(len(amounts))
        for i in range(3):
            j = counts.sum(0) - i
            use = (j >= 0) & (j <= 3)
            group_norm[use] += family[0][i, sums[0, use]] * family[1][j[use], sums[1, use]]
        assert np.all(exact > 0) and np.all(group_norm >= exact * (1 - 1e-9))
        return np.stack(
            [assigned - np.log(normalizer), identity, assigned - np.log(group_norm), assigned - np.log(exact)]
        )


def design(x):
    active = paying(x) & x.BookingSize.eq(1).to_numpy() & x.TotalPaid.notna().to_numpy()
    fees = x[[FEES[i] for i in [1, 2, 0, 3, 4]]].fillna(0.0).to_numpy(int)
    np.testing.assert_array_equal(fees[active].sum(1), x.TotalPaid[active])
    total = fees.sum(1)
    age = x.Age.fillna(27).to_numpy()
    lane = pd.get_dummies(x.Deck + x.Side, dummy_na=True, dtype=float).to_numpy()
    position = x.CabinNumber.fillna(0).to_numpy()
    spatial = np.exp(-0.5 * ((position[:, None] - np.arange(0, 2001, 200)) / 160.0) ** 2)
    area = (lane[:, :, None] * spatial[:, None, :]).reshape(len(x), -1)
    count = (fees > 0).sum(1)
    controls = np.c_[
        np.ones(len(x)),
        0.65 * lane,
        0.8 * area,
        0.3 * pd.get_dummies(x.Destination, dummy_na=True, dtype=float),
        0.3 * np.exp(-0.5 * ((age[:, None] - [15, 22, 30, 45, 60]) / [6, 5, 7, 10, 12]) ** 2),
        0.4 * np.eye(6)[count],
        0.4 * np.exp(-0.5 * ((np.log(total[:, None].clip(1)) - np.arange(5.5, 9, 0.33)) / 0.3) ** 2),
    ]
    return active, fees, controls


def rarity(controls, fees, t, q, y):
    # Learn whether unusual bill totals matter after controlling for
    # amounts and service mix. Count only *other* training bookings.
    total = fees.sum(1)
    adjusted = 2 * total + (fees > 0).sum(1)
    personal = fees[:, 2:].sum(1)
    fraction = personal / (total + 1.0)
    mix = fees / (1 + total[:, None])
    cov = np.c_[
        controls,
        0.29 * np.log1p(fees),
        0.48 * mix,
        0.35 * np.log1p(personal),
        0.35 * np.tanh((fees - 350) / 200),
        0.4 * np.tanh((personal - 200) / 200),
    ]
    anchor = fit_additive(cov, t, q, y)
    narrow = np.sort(adjusted[t])

    def counts(r, offset=0):
        matches = np.searchsorted(narrow, adjusted + offset + r, side="right") - np.searchsorted(
            narrow, adjusted + offset - r
        )
        if abs(offset) <= r:
            matches[t] -= 1
        return matches

    near = counts(1)
    expected = counts(64) * 3 / 129
    contrast = np.log((1 + near) / (1 + expected))
    # Refit the same design after shifting the narrow price window away
    # from the observed total while retaining the coarse price neighborhood.
    displaced = np.log((1 + 0.5 * (counts(1, 32) + counts(1, -32))) / (1 + expected))
    patterns = np.c_[np.ones(len(fees)), fraction - 0.5, np.sum(mix**2, axis=1) - 0.5]
    peak = np.maximum(0, near - expected) / (1 + near)
    unseen = (near == 0).astype(float)
    effects = []
    for signal in [contrast, displaced, peak, unseen]:
        effects.append(fit_additive(np.c_[cov, 0.25 * signal[:, None] * patterns], t, q, y) - anchor)
    return np.vstack(effects)


def predictions(ids, g, y, refs):
    x, truth, orders, roster = load_manifest()
    for a, b in ((ids, roster), (g, orders), (y, truth)):
        np.testing.assert_array_equal(a, b)
    active, fees, controls = design(x)
    law = Law(int(fees[active].sum(1).max()))
    result = {k: np.full((9, len(p)), np.nan) for k, p in refs.items() if k != "strong"}
    for tag in TAGS:
        t, q = split(tag)
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        t, q = t[active[t]], q[active[q]]
        key = "test" if tag == "full" else tag[:-1]
        idx = q - len(y) if key == "test" else q
        assert np.isnan(result[key][:, idx]).all()
        h0, h1 = [law.forecast(law.fit(fees, t[y[t] == j]), fees[q]) for j in [0, 1]]
        result[key][:, idx] = np.vstack(
            [fit_additive(controls, t, q, y), h1 - h0, rarity(controls, fees, t, q, y)]
        )
        print(tag, len(t), len(q), flush=True)
    result["strong"] = result["fresh"]
    for k, p in refs.items():
        use = active[len(y) :] if k == "test" else active[: len(y)]
        np.testing.assert_array_equal(np.isfinite(result[k]).all(0), use & np.isfinite(p))
    return result


def shifts(values, p):
    baseline, full, assignment, within, amounts, rare, displaced, peak, unseen = values
    overall = baseline + full - odds(p)
    shape = full - assignment
    supported = np.where(
        overall * shape > 0, np.sign(shape) * np.minimum(np.abs(shape), np.abs(overall)), 0.0
    )
    changes = dict(
        combined=overall,
        assignment=baseline + assignment - odds(p),
        shape=shape,
        supported=supported,
        within_family=within,
        within_amounts=amounts,
        family_counts=within - amounts,
        rare=rare,
        displaced=displaced,
        peak=peak,
        unseen=unseen,
    )
    return {k: np.where(np.isfinite(d), 0.5 * d, 0.0) for k, d in changes.items()}


def price_comparison(y, g, refs, pred, changes, panels):
    # Fixed predictions and paired order resampling. This describes the
    # observed instability, without simulating model refits.
    rows = np.flatnonzero(np.isfinite(pred["fold"][0]))
    assert len(np.unique(g[rows])) == len(rows)

    def losses(k, method):
        z = odds(refs[k][rows]) + changes[k][method][rows]
        return np.logaddexp(0, np.where(y[rows], -z, z))

    sample = np.stack([losses(k, "displaced") - losses(k, "rare") for k in panels])
    rng = np.random.default_rng(20261214)
    draws = np.stack([sample[:, rng.integers(len(rows), size=len(rows))].sum(1) for _ in range(2000)])
    return {
        k: dict(
            gain=round(float(sample[i].sum()), 3),
            bootstrap_95=np.quantile(draws[:, i], [0.025, 0.975]).round(3).tolist(),
        )
        for i, k in enumerate(panels)
    }


def run():
    ids, g, y, refs, splits = setup()
    pred = predictions(ids, g, y, refs)
    test = refs["test"]
    seen = np.zeros(len(test), bool)
    paths = sorted(csv for csv in (ART / "local_d14/shortlist").glob("*.csv") if int(csv.name[:2]) <= 16)
    assert len(paths) == 16
    for csv in paths:
        df = pd.read_csv(csv)
        np.testing.assert_array_equal(df.PassengerId, ids[len(y) :])
        seen |= df.Transported.to_numpy() != (test >= 0.5)
    common = np.isfinite(pred["fold"][0]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")]
    )
    confident = common & (abs(refs["fold"] - 0.5) >= 0.3)
    changes = {k: shifts(pred[k], v) for k, v in refs.items()}
    results = dict(
        support={k: int(np.isfinite(v[0]).sum()) for k, v in pred.items()},
        common=int(common.sum()),
        confident=int(confident.sum()),
    )
    print(results, flush=True)
    OUT.mkdir(exist_ok=True)
    for name, delta in changes["test"].items():
        flip = (odds(test) + delta >= 0) != (test >= 0.5)
        row = dict(changed=int(flip.sum()), novel=int((flip & ~seen).sum()))
        for k, blocks in splits.items():
            d = changes[k][name]
            p = refs[k]
            q = np.flatnonzero(np.isfinite(pred[k][0]))
            r = compare(y, p, d, q)
            r["by_fold"] = [compare(y, p, d, i)["net"] for i in blocks]
            assert sum(r["by_fold"]) == r["net"]
            row[k] = r
        for k, mask in [("common_fixed", common), ("confident_fixed", confident)]:
            row[k] = compare(y, refs["fold"], changes["fold"][name], np.flatnonzero(mask))["fixed"]
        conf_use = np.isfinite(pred["fold"][0]) & (abs(refs["fold"] - 0.5) >= 0.3)
        row["main_confident"] = compare(y, refs["fold"], changes["fold"][name], np.flatnonzero(conf_use))
        row["toward_confident_common"] = int(
            np.sum(confident & (changes["fold"][name] * (2 * y.astype(int) - 1) > 0))
        )
        results[name] = row
        print(name, [(row[k]["net"], row[k]["log_gain"]) for k in splits], row["changed"], flush=True)
        if row["changed"] and all(row[k]["net"] > 0 and row[k]["log_gain"] > 0 for k in splits):
            np.savez_compressed(
                OUT / f"{name}.npz", ids=ids[len(y) :], delta=delta, **{k: changes[k][name] for k in splits}
            )
    results["rare_over_displaced"] = price_comparison(y, g, refs, pred, changes, splits)
    print(results["rare_over_displaced"])
    (OUT / "summary.json").write_text(json.dumps(results, indent=2) + "\n")
    print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, "MiB")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
