"""Nested density prediction after adjusting for the age and route of each bill."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import joint_fares as jf
from experiments.local_d14.roster_contrasts import sha256

pp, pt, ap = jf.pp, jf.pt, jf.ap
PROTOCOL = "b1eaeb34"
CACHED = jf.ROOT / "artifacts/local_d15" / PROTOCOL / "ratio.npz"
NAMES = ("reference", "conditional", "age", "route", "uniform")
GROUPS = ("all", "age", "route", "age_route")


def weights(density):
    x = density / density.sum(0)
    w = np.full(len(x), 1 / len(x))
    basis = np.eye(len(x))[:-1] - np.eye(len(x))[-1]

    def value(u):
        return np.log(u @ x).sum() + np.log(u).sum()

    for _ in range(80):
        z = x / (w @ x)
        grad = basis @ (z.sum(1) + 1 / w)
        if np.max(abs(grad)) < 1.0e-8:
            break
        hess = basis @ (z @ z.T + np.diag(1 / w**2)) @ basis.T
        step = basis.T @ np.linalg.solve(hess, grad)
        length = min(1.0, 0.95 / np.max(-step / w))
        while value(w + length * step) < value(w) - 1.0e-10:
            length *= 0.5
            assert length > 1.0e-10
        w += length * step
    assert np.all(w > 0) and abs(w.sum() - 1) < 1e-12
    np.testing.assert_allclose((x / (w @ x)).sum(1) + 1 / w, len(x) + x.shape[1], rtol=0, atol=1.0e-6)
    return w


def forecast(h, g, z, sd, age, route, fold, tariffs):
    peak = ap.PEAK[h]
    support, prior = pt.catalog(h, tariffs, "paired")
    K = pt.densities(z, np.hypot(sd, 0.15), peak, support, prior)
    bank = pp.kernels(g, z, sd, peak)
    spec = [age, route, 3 * age + route]

    def distribution(rows, train):
        kin = K if rows is None else [m[rows] for m in K]
        neighbors = bank if rows is None else [m[rows][:, rows] for m in bank]
        order, level = (g, z) if rows is None else (g[rows], z[rows])
        theta, mix = pt.fit(kin, prior, np.flatnonzero(train))
        cat = np.stack([m @ theta for m in kin])
        pdf = pp.densities(order, level, peak, neighbors, cat, mix, train, 0.5)
        return pdf, mix

    def predict(train):
        assert not np.intersect1d(g[train], g[~train]).size
        base, mix = distribution(None, train)
        table = np.tile(base * np.array([[1 - mix], [mix]]), (4, 1, 1))
        for j, group in enumerate(spec, 1):
            for k in np.unique(group[~train]):
                rows = np.flatnonzero(group == k)
                t = train[rows]
                if np.unique(g[rows[t]]).size < 2:
                    continue
                density, rate = distribution(rows, t)
                table[j][:, rows] = density * np.array([[1 - rate], [rate]])
        assert np.isfinite(table).all() and (table > 0).all()
        return table, base, mix

    inner = np.full((4, 4, len(g)), np.nan)
    outer = np.full((4, 2, len(g)), np.nan)
    reference = np.empty(len(g))
    rate = np.empty(len(g))
    for k in range(4):
        q = fold == k
        table, b, mix = predict(~q)
        outer[:, :, q] = table[:, :, q]
        reference[q] = np.log(b[1, q] / b[0, q])
        rate[q] = mix
        for j in range(k):
            v = fold == j
            table, _, _ = predict(~(q | v))
            total = table.sum(1)
            inner[k][:, v] = total[:, v]
            inner[j][:, q] = total[:, q]

    combo = np.zeros((len(NAMES), 4, 4))
    combo[0, :, 0] = 1
    combo[4] = 0.25
    for k in range(4):
        scores = inner[k][:, fold != k]
        assert np.isfinite(scores).all() and np.isnan(inner[k][:, fold == k]).all()
        combo[1, k] = weights(scores)
        for j in (1, 2):
            cols = [0, j]
            combo[1 + j, k, cols] = weights(scores[cols])
    dist = np.einsum("aik,kli->ali", combo[:, fold], outer)
    ratio = np.log(dist[:2, 1] / dist[:2, 0]) - np.log(rate / (1 - rate))
    np.testing.assert_allclose(ratio[0], reference, atol=1.0e-12, rtol=0)
    ratio[0] = reference
    ll = np.log(dist.sum(1))
    by_fold = np.stack([ll[:, fold == k].sum(1) for k in range(4)], axis=1)
    gain = by_fold - by_fold[0]
    return ratio, by_fold[0], gain, combo


def run():
    x, g, ids = jf.roster()
    u, inv = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(pt.SEED).permutation(len(u)) % 4)[inv]
    tariffs = pt.port_lattice.counts()
    ref = json.loads((pp.REPORT / "peer_prices.json").read_text())["by_fold_log_density"]
    ratios = np.full((2, len(ids)), np.nan)
    details = {}
    all_gains = []
    for h, i, L, sd, age, route, _ in ap.inputs(x, g):
        z = L - ap.AGE[h, age] - ap.ROUTE[h, route]
        name = ap.HOME[h]
        ratios[:, i], check, gain, combo = forecast(h, g[i], z, sd, age, route, fold[i], tariffs)
        np.testing.assert_allclose(check, ref[name]["combined"], atol=0.000051, rtol=0)
        all_gains.append(gain)
        details[name] = dict(
            n=len(i),
            delta=gain.round(6).tolist(),
            total=gain.sum(1).round(6).tolist(),
            weights=combo[1:4].round(6).tolist(),
        )
        print(name, len(i), gain.sum(1).round(3), combo[1].mean(0).round(3), flush=True)
    total = np.sum(all_gains, axis=0)
    passed = bool(
        (total[1] > 0).sum() >= 3 and total[1].sum() > 0 and sum(d[1].sum() for d in all_gains[:2]) > 0
    )
    assert np.all(np.isfinite(ratios).sum(1) == 6456)
    report = dict(
        protocol=PROTOCOL,
        methods=NAMES,
        weight_columns=GROUPS,
        weight_rows=NAMES[1:4],
        details=details,
        by_fold=total.round(6).tolist(),
        net=total.sum(1).round(6).tolist(),
        pass_density=passed,
        limits="Cross-fitted visible charge likelihood only. The age contrast on Mars was inspected before defining this comparison. No transport outcomes.",
    )
    if passed:
        CACHED.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHED, ids=ids, groups=g, fold=fold, ratios=ratios)
        report["sha256"] = sha256(CACHED)
    print(total[1].round(3), report["net"], passed, flush=True)
    (jf.REPORT / "conditional_fares.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
