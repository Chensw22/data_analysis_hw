"""Learn a G-cabin contrast for young single passengers from the opposite side only."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import restored_neighbors as rn, ticket_response as tr

fs, ps, cv = tr.fs, tr.ps, tr.cv
PROTOCOL = "d37114d1"
NAMES = ("opposite", "same", "both", "adult_reverse", "adult", "shrink", "gap_two")
SEED = 20270410


def design(x, g, ids, cell):
    assert "Transported" not in x
    full, recovered = rn.recover(x, ids)
    current = cv.at.profiles(full, g)[0]
    cv.equal(current[~recovered], cell[~recovered])
    cv.equal(((current == 4) & (cell != 4)).sum(), 2)
    cabin = full.CabinNumber.fillna(-1).to_numpy(int)
    side = full.Side.eq("S").fillna(False).to_numpy(bool)
    age = x.Age.to_numpy(float)
    single = (np.bincount(g)[g] == 1) & (current == 4) & full.Deck.eq("G").fillna(False).to_numpy(bool)
    use = single & x.Deck.notna().to_numpy() & (age >= 13)
    band = np.where(use, np.digitize(age, [18, 25, 45]), -1)
    center = side & (cabin >= 650) & (cabin <= 1250)
    route = np.unique(x.Destination.fillna("?"), return_inverse=True)[1]
    group = route * 4 + side * 2 + center
    occupied = {(s, p) for s, p in zip(side[single], cabin[single], strict=True)}
    cv.equal(len(occupied), single.sum())
    D = np.zeros((len(g), 4))
    for j in range(1, 5):
        D[use, j - 1] = [
            sum((s, p + k) in occupied for k in (-j, j)) - 1
            for s, p in zip(side[use], cabin[use], strict=True)
        ]
        if j <= 2:
            for tag in ("P", "S"):
                val, mask = rn.adjacent_solo.field(full, g, side=tag, gap=j, min_age=13)
                index = mask & x.Deck.notna().to_numpy()
                cv.equal(index, use & (side == (tag == "S")))
                cv.equal(D[index, j - 1], -val[index])
    return band, side, group, D


def center(v, c):
    _, idx, count = np.unique(c, return_inverse=True, return_counts=True)
    means = np.bincount(idx, weights=v) / count
    return v - means[idx]


def beta(D, y, c, penalty):
    a = center(D, c)
    b = center(y, c)
    value = a @ b / (penalty + 0.25 * (a @ a))
    # The centered numerator is unchanged if only the exposure is centered.
    assert abs(a @ y - value * (penalty + 0.25 * (a @ a))) < 1e-10
    return value


def predict(r, g, y, plans, inputs):
    band, side, group, D = inputs
    out = np.tile(r, (len(NAMES), 1))
    record = []
    for t, q in plans:
        assert max(t) < len(y) and not np.intersect1d(g[t], g[q]).size
        for s in (False, True):
            j = q[(band[q] == 0) & (side[q] == s)]
            young = band[t] == 0
            other = side[t] != s

            def train(mask, k=0, penalty=4):
                i = t[mask]
                return beta(D[i, k], y[i], group[i], penalty)

            first = train(young & other)
            adult = train((band[t] > 0) & other)
            coeff = [
                first,
                train(young & ~other),
                train(young),
                -adult,
                adult,
                train(young & other, penalty=16),
                train(young & other, 1),
            ]
            offset = np.outer(coeff, D[j, 0])
            offset[-1] = D[j, 1] * coeff[-1]
            out[:, j] = tr.shift(r[j], offset)
            record.append(dict(side="S" if s else "P", n=len(j), beta=np.round(coeff, 7).tolist()))
    return out, record


def permute(y, g, inputs):
    band, side, c, D = inputs
    rng = np.random.default_rng(SEED)
    stats = np.zeros((5000, 4, 4, 2))
    counts = []
    for b in range(4):
        for s in range(2):
            i = np.flatnonzero(((band == b) & (side == s))[: len(y)])
            cv.equal(len(i), len(np.unique(g[i])))
            target = y[i]
            V = D[i].copy()
            var = np.zeros(4)
            samples = np.tile(target, (5000, 1))
            for level in np.unique(c[i]):
                j = c[i] == level
                V[j] -= V[j].mean(0)
                if j.sum() > 1:
                    samples[1:, j] = rng.permuted(samples[1:, j], axis=1)
                    var += np.sum(V[j] ** 2, axis=0) * np.var(target[j], ddof=1)
                cv.equal(samples[:, j].sum(1), np.full(len(samples), target[j].sum()))
            assert (var > 0).all()
            stats[:, b, :, s] = (samples @ V) / np.sqrt(var)
            counts.append(
                dict(
                    band=b,
                    side="S" if s else "P",
                    n=len(i),
                    total=np.bincount(D[i, 0].astype(int) + 1, minlength=3).tolist(),
                    positive=np.bincount(D[i, 0].astype(int) + 1, weights=target, minlength=3)
                    .astype(int)
                    .tolist(),
                )
            )
    weak = stats.min(3)
    target = weak[0, 0, 0]
    return dict(
        seed=SEED,
        n=4999,
        counts=counts,
        standardized=stats[0].round(6).tolist(),
        observed=target,
        raw=float(np.mean(weak[:, 0, 0] >= target - 1e-12)),
        adjusted=float(np.mean(weak.max((1, 2)) >= target - 1e-12)),
    )


def run():
    args, cell, panels, folds, ref, sources, z = fs.references()
    x, y, g, ids = args
    n = len(y)
    inputs = design(x, g, ids, cell)
    band, side, _, D = inputs
    perms = permute(y, g, inputs)
    parts = []
    detail = {}
    sub = {}
    for name, f, r in zip(panels, folds, ref, strict=True):
        plans = [(np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f)]
        out, detail[name] = predict(r, g, y, plans, inputs)
        cv.equal(out[:, band[:n] != 0], np.tile(r[band[:n] != 0], (len(out), 1)))
        parts.append((r, out))
    result = tr.assess(args, cell, panels, folds, ref, z, parts, NAMES)
    ok = True
    for s in (0, 1):
        mask = ((band == 0) & (side == s))[:n]
        labels = [ps.po.paired(y, mask, r, out[0]) for r, out in parts]
        net = sum(v["net"] for v in labels)
        gain = sum(v["log_gain"] for v in labels)
        sub["PS"[s]] = dict(folds=labels, net=net, gain=gain)
        ok &= net > 0 and gain > 0
    cv.equal(sum(v["net"] for v in sub.values()), sum(v["net"] for v in result["primary"].values()))
    base = fs.rf.updated(z["base"], z["full"], z["rows"], cell)[2][1]
    formal, detail["full"] = predict(base, g, y, [(np.arange(n), np.arange(n, len(g)))], inputs)
    result.update(
        protocol=PROTOCOL,
        panels=panels,
        methods=NAMES,
        sources=sources,
        permutation=perms,
        by_side=sub,
        sizes=[int(sum(band[:n] == 0)), int(sum(band[n:] == 0))],
        detail=detail,
        formal=tr.formal(base[n:], formal[:, n:], z),
        selected=bool(result["advance"] and ok and perms["adjusted"] < 0.05),
        limits="Observed subgroup rates before specification. Permutations test within-stratum association only. The contrast uses the outcomes of training orders on the other side; passengers in evaluation have no target input.",
    )
    (cv.REPORT / "age_neighbors.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(sub["P"]["net"], sub["S"]["net"], perms["raw"], perms["adjusted"], result["formal"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
