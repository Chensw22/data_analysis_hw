"""Cross-predict the effect of a wider cabin neighborhood after conditioning on immediate neighbors."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import age_neighbors as an

fs, ps, cv, tr = an.fs, an.ps, an.cv, an.tr
PROTOCOL = "f4edad79"
NAMES = ("opposite", "same", "both", "shrink", "route", "all_three", "two", "three", "later")
SEED = 20270411


def strata(c, D, route=False):
    return 3 * (c if route else c % 4) + D[:, 0].astype(int) + 1


def verify(u, y, group):
    # Within any group of m, each centered cross product equals 1/m times
    # the sum of all distinct unordered pair differences multiplied together.
    g = 0.0
    h = 4.0
    for k in np.unique(group):
        z = np.flatnonzero(group == k)
        i, j = np.triu_indices(len(z), 1)
        dx = u[z[i]] - u[z[j]]
        g += dx @ (y[z[i]] - y[z[j]]) / len(z)
        h += 0.25 * (dx @ dx) / len(z)
    return g / h


def predict(r, g, y, plans, inputs):
    band, side, c, D = inputs
    group = strata(c, D)
    routed = strata(c, D, True)
    u = D[:, 1] + D[:, 2]
    fields = np.column_stack([u, u, u, u, u, u + D[:, 0], D[:, 1], D[:, 2], D[:, 2] + D[:, 3]])
    out = np.tile(r, (len(NAMES), 1))
    record = []
    for t, q in plans:
        assert max(t) < len(y) and not np.intersect1d(g[t], g[q]).size
        train = t[band[t] == 3]
        for s in (False, True):
            j = q[(band[q] == 3) & (side[q] == s)]
            opposite = train[side[train] != s]
            same = train[side[train] == s]
            coef = []
            for k, i in enumerate((opposite, same, train, train, *([opposite] * 5))):
                codes = (routed if k == 4 else group)[i]
                val = an.beta(fields[i, k], y[i], codes, 16 if k == 3 else 4)
                if k == 0:
                    assert abs(val - verify(u[i], y[i], codes)) < 1e-12
                coef.append(val)
            # Immediate counts are constant within each centered group.
            assert abs(coef[5] - coef[0]) < 1e-12
            out[:, j] = tr.shift(r[j], (fields[j] * coef).T)
            record.append(np.round(coef, 7).tolist())
    return out, record


def permute(y, inputs, route):
    band, side, c, D = inputs
    rng = np.random.default_rng(SEED)
    groups = strata(c, D, route)
    spans = [(i, j) for i in range(2, 5) for j in range(i, 5)]
    z = np.zeros((10000, 4, len(spans), 2))
    var = np.zeros(z.shape[1:])
    for b in range(4):
        for s in range(2):
            i = np.flatnonzero(((band == b) & (side == s))[: len(y)])
            V = np.column_stack([D[i, a - 1 : j].sum(1) for a, j in spans])
            L = np.tile(y[i], (len(z), 1))
            for h in np.unique(groups[i]):
                live = groups[i] == h
                V[live] -= V[live].mean(0)
                if live.sum() > 1:
                    L[1:, live] = rng.permuted(L[1:, live], axis=1)
                    var[b, :, s] += (V[live] ** 2).sum(0) * L[0, live].var(ddof=1)
                cv.equal(L[:, live].sum(1), np.full(len(z), L[0, live].sum()))
            z[:, b, :, s] = -L @ V
    assert (var > 0).all()
    sep = z / np.sqrt(var)
    joint = z.sum(3) / np.sqrt(var.sum(2))

    def summarize(stat, absolute):
        observed = stat[0, 3, spans.index((2, 3))]
        raw = stat[:, 3, spans.index((2, 3))]
        return dict(
            value=observed,
            raw=float(np.mean(raw >= observed - 1e-12)),
            adjusted=float(np.mean(absolute.max((1, 2)) >= observed - 1e-12)),
        )

    return dict(
        draws=len(z) - 1,
        seed=SEED,
        windows=spans,
        scores=sep[0].round(5).tolist(),
        weaker=summarize(sep.min(3), np.maximum(sep.min(3), -sep.max(3))),
        pooled=summarize(joint, abs(joint)),
    )


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    inputs = an.design(x, g, ids, cell)
    band, side, _, D = inputs
    perm, other = [permute(y, inputs, v) for v in (False, True)]
    parts = []
    coeff = {}
    for name, f, r in zip(panels, folds, ref, strict=True):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, coeff[name] = predict(r, g, y, plans, inputs)
        cv.equal(out[:, band[:n] != 3], np.tile(r[band[:n] != 3], (len(out), 1)))
        parts.append((r, out))
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    sub = {}
    for s in (0, 1):
        mask = ((band == 3) & (side == s))[:n]
        scores = [ps.po.paired(y, mask, r, out[0]) for r, out in parts]
        sub["PS"[s]] = {key: sum(v[key] for v in scores) for key in ("fixed", "harmed", "net", "log_gain")}
    for key in ("fixed", "harmed", "net"):
        cv.equal(sum(v[key] for v in sub.values()), sum(v[key] for v in result["primary"].values()))
    base = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    trial, coeff["full"] = predict(base, g, y, [(np.arange(n), np.arange(n, len(g)))], inputs)
    ok = all(min(v["net"], v["log_gain"]) > 0 for v in sub.values())
    selected = result["advance"] and ok and max(perm[k]["adjusted"] for k in ("weaker", "pooled")) < 0.05
    result.update(
        protocol=PROTOCOL,
        methods=NAMES,
        panels=panels,
        sources=sources,
        permutation=perm,
        with_route=other,
        by_side=sub,
        sizes=[int(sum(band[:n] == 3)), int(sum(band[n:] == 3))],
        coefficients=coeff,
        formal=tr.formal(base[n:], trial[:, n:], z),
        selected=bool(selected),
        limits="Adaptive choice of age group and width after checking development labels. Permutations cover the stated intervals only; correlated validation panels.",
    )
    (cv.REPORT / "outer_cabins.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sub, perm["weaker"], perm["pooled"], result["primary"]["aligned"], result["formal"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
