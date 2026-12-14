"""Infer two latent deck assignments along each planet's raw-bill ordering."""

import json
from numba import njit
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import joint_sequence as j
from experiments.local_d14.joint_sequence import REPORT, ps, sq, up

NAMES = ("coupled", "unlabelled", "narrow", "wide", "aligned", "random", "initial")


def layouts(x, g, rows):
    for h, i, L, _, a, r, _ in ps.ap.inputs(x, g):
        if h > 1:
            continue
        use = np.isin(i, rows) & x.Deck.iloc[i].notna().to_numpy()
        k = np.searchsorted(rows, i[use])
        up.equal(rows[k], i[use])
        decks, code, freq = np.unique(
            x.Deck.iloc[rows[k]].to_numpy(), return_inverse=True, return_counts=True
        )
        assert "".join(decks) == ("EFG", "DEF")[h]
        prior = freq / len(k)
        measured = 0.97 * np.eye(3)[code] + 0.03 * prior[code, None]
        z = L - ps.ap.AGE[h, a] - ps.ap.ROUTE[h, r]
        idx = np.zeros(len(k))
        seq = [sq.sequence(idx, v[use], shuffle) for v, shuffle in [(L, False), (z, False), (L, True)]]
        yield k, prior, measured, seq


@njit
def scan(emit, keep, prior):
    msg = np.empty_like(emit)
    joint = np.outer(prior, prior)
    lo = prior.copy()
    hi = prior.copy()
    for i, s in enumerate(keep):
        reset = 1 - s
        total = 0.0
        for a in range(3):
            for b in range(3):
                p = (
                    s * s * joint[a, b]
                    + reset * reset * prior[a] * prior[b]
                    + s * reset * (lo[a] * prior[b] + prior[a] * hi[b])
                )
                msg[i, a, b] = p
                joint[a, b] = p * emit[i, a, b]
                total += joint[a, b]
        for a in range(3):
            lo[a] = hi[a] = 0.0
        for a in range(3):
            for b in range(3):
                joint[a, b] /= total
                lo[a] += joint[a, b]
                hi[b] += joint[a, b]
    return msg


def infer(prior, measured, seq, w, low, high, width):
    order, gap = seq
    lo = (1 - w[:, None, None]) * measured[:, :, None]
    up = w[:, None, None] * measured[:, None, :]
    emission = lo * low[:, None, None] + up * high[:, None, None]
    s = np.exp(-gap / width)
    obs = emission[order]
    left = scan(obs, s, prior)
    right = scan(obs[::-1], np.r_[0.0, s[:0:-1]], prior)[::-1]
    both = left * right / np.outer(prior, prior)
    # Integrate the visible deck of the query exactly once, excluding the query's own outcome.
    result = np.empty(len(order))
    result[order] = (both * up[order]).sum((1, 2)) / (both * (lo + up)[order]).sum((1, 2))
    return result


def estimates(data, arrays, t, q, labels):
    a, b, w = sq.response(arrays, t, labels, "conditional")
    low, high = np.ones((2, len(a)))
    low[t] = np.where(labels, a[t], 1 - a[t])
    high[t] = np.where(labels, b[t], 1 - b[t])
    assert (low[q] == 1).all() and (high[q] == 1).all()
    votes = np.tile(w, (len(NAMES), 1))
    for k, prior, d, seq in data:
        observed = (low[k], high[k])
        for col, index in [(0, 0), (1, 0), (4, 1), (5, 2)]:
            context = (np.ones(len(k)),) * 2 if col == 1 else observed
            pair = np.array([infer(prior, d, seq[index], w[k], *context, scale) for scale in (5.0, 50.0)])
            votes[col, k] = pair.mean(0)
            if col == 0:
                votes[2:4, k] = pair
    return a[q] + (b[q] - a[q]) * votes[:, q]


def run():
    x, y, g, ids, base = sq.age_transfer.inputs()
    n = len(y)
    rows, _, arrays, seq = j.design(x, g)
    X, Z, U, Q = arrays
    assert Z.shape[1] == 67
    plain = X, Z[:, :31], U, Q
    data = list(layouts(x, g, rows))
    i = rows[rows < n]
    pos = np.sort(np.concatenate([k[k < len(i)] for k, *_ in data]))
    take = i[pos]
    ref = json.loads((REPORT / "joint_sequence.json").read_text())
    native, paired, parts, counts = [], [], [], []
    for index, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        f = ps.late_transfer.inputs(key, ids, g, n)[0][i]
        out = np.full((len(NAMES), len(i)), np.nan)
        baseline = np.empty(len(i))
        for fold in np.unique(f):
            t, q = np.where(f != fold)[0], np.where(f == fold)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            labels = y[i[t]]
            init = ps.coefficients(arrays, t, labels, "conditional")[0]
            beta = j.fit(init, j.fitdata(arrays, seq, t, labels))
            baseline[q] = j.forecast(beta, arrays, seq, t, q, labels)
            out[:, q] = estimates(data, plain, t, q, labels)
        assert int(((baseline >= 0.5) == y[i]).sum()) == ref["correct"][index][1]
        assert np.isfinite(out).all()
        native.append((out[-1, pos], out[:-1, pos]))
        paired.append((baseline[pos], out[:, pos]))
        final = np.tile(p, (len(NAMES), 1))
        final[:, take] = 0.75 * p[take] + 0.25 * out[:, pos]
        parts.append((p, final))
        correct = ((np.vstack([baseline, out])[:, pos] >= 0.5) == y[take]).sum(1).tolist()
        counts.append(correct)
        print(key, correct, flush=True)
    assess = ps.sleep_propensity.assess
    basic, _ = assess(y[take], g[take], native, NAMES[:-1])
    vs_joint, _ = assess(y[take], g[take], paired, NAMES)
    full, ok = assess(y, g, parts, NAMES)
    ok = ok and all(v["coupled"][metric][0] > 0 for v in (basic, vs_joint) for metric in ("net", "log_gain"))
    result = dict(
        protocol="06f49573",
        panels=up.PANELS,
        arms=["joint", *NAMES],
        n=len(take),
        correct=counts,
        order=["mean", "lower", "upper"],
        vs_initial=basic,
        vs_joint=vs_joint,
        full=full,
        advance=bool(ok),
        limits="Exploratory model informed by label-conditioned pair counts. Only training bookings contribute outcome likelihoods. All six splits reuse the same labels.",
    )
    (REPORT / "deck_process.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
