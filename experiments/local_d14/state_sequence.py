"""Marginalize a persistent price effect along the sorted visible charges of a deck."""

import json
import numpy as np
from scipy.special import expit, logit, roots_hermitenorm
from threadpoolctl import threadpool_limits

from experiments.local_d14 import age_transfer, state_position
from experiments.local_d14.state_position import REPORT, ps, up

ARMS = ("mixture", "narrow", "wide", "aligned", "no_deck", "random")
NODES, PRIOR = roots_hermitenorm(15)
PRIOR /= PRIOR.sum()


def marginal(weights):
    # A passenger with no observed context must retain the input probability.
    lo = logit(weights) - 24.0
    hi = lo + 48.0
    for _ in range(50):
        center = (lo + hi) / 2
        prob = expit(center[:, None] + 3 * NODES)
        above = prob @ PRIOR > weights
        hi = np.where(above, center, hi)
        lo = np.where(above, lo, center)
    np.testing.assert_allclose(prob @ PRIOR, weights, atol=1.0e-12, rtol=0)
    return prob


def sequence(group, price, shuffle=False):
    sort = np.lexsort((price, group))
    gap = np.r_[np.inf, np.diff(price[sort])]
    gap[1:][np.diff(group[sort]) != 0] = np.inf
    if shuffle:
        # Preserve the spacings but randomly assign passengers to the sorted slots.
        sort = np.lexsort((np.random.default_rng(20270204).random(len(sort)), group))
    assert (gap >= 0).all()
    return sort, gap


def tables(x, g, rows):
    assert "Transported" not in x
    raw, aligned, home = np.full((3, len(g)), np.nan)
    for h, i, L, _, a, r, _ in ps.ap.inputs(x, g):
        raw[i] = L
        aligned[i] = L - ps.ap.AGE[h, a] - ps.ap.ROUTE[h, r]
        home[i] = h
    deck = x.Deck.fillna("?").to_numpy()[rows]
    ok = deck != "?"
    k = np.flatnonzero(ok)
    idx = rows[k]
    group = 10 * home[idx] + np.unique(deck[k], return_inverse=True)[1]
    return k, (
        sequence(group, raw[idx]),
        sequence(group, aligned[idx]),
        sequence(home[idx], raw[idx]),
        sequence(group, raw[idx], True),
    )


def scan(emission, stay):
    # The returned message for a passenger excludes their own emission.
    messages = np.empty_like(emission)
    mass = PRIOR
    for j in range(len(stay)):
        row = stay[j] * mass + (1 - stay[j]) * PRIOR
        messages[j] = row
        mass = row * emission[j]
        mass = mass / mass.sum()
    return messages


def posterior(seq, likelihood, prob, width):
    order, gap = seq
    stay = np.exp(-gap / width)
    e = likelihood[order]
    left = scan(e, stay)
    right = scan(e[::-1], np.r_[0.0, stay[:0:-1]])[::-1]
    both = left * right / PRIOR
    result = np.empty(len(order))
    result[order] = np.sum(prob[order] * both, axis=1) / both.sum(1)
    return result


def response(arrays, t, labels, mode="joint"):
    _, _, prior, ratio = arrays
    b, X, Z = ps.coefficients(arrays, t, labels, mode)
    score = X @ b[: X.shape[1]]
    gate = prior + ratio + Z @ b[X.shape[1] : -1]
    return expit(score), expit(score + 3 * b[-1]), expit(gate)


def predict(table, arrays, t, q, labels, mode="joint"):
    k, seq = table
    assert len(t) == len(labels) and not np.intersect1d(t, q).size
    a, b, w = response(arrays, t, labels, mode)
    grid = marginal(w)
    prob = (1 - grid) * a[:, None] + grid * b[:, None]
    likelihood = np.ones_like(prob)
    likelihood[t] = np.where(labels[:, None], prob[t], 1 - prob[t])
    assert (likelihood[q] == 1).all()
    base = (1 - w) * a + w * b
    est = np.tile(base, (len(ARMS) + 1, 1))
    for m, s in enumerate(seq):
        for j, width in enumerate((5, 50)):
            v = posterior(s, likelihood[k], prob[k], width)
            if not m:
                est[2 + j, k] = v
            col = 1 if m == 0 else m + 3
            if j == 0:
                est[col, k] = 0.5 * v
            else:
                est[col, k] += 0.5 * v
    return est[:, q]


def run():
    x, y, g, ids, base = age_transfer.inputs()
    rows, raw = ps.design(x, g)
    arrays = list(state_position.designs(x, rows, raw))[1]
    i = rows[rows < len(y)]
    table = tables(x, g, rows)
    old = json.loads((REPORT / "state_position.json").read_text())
    native, parts, totals = [], [], []
    for key, p in zip(up.PANELS, base, strict=True):
        f = ps.late_transfer.inputs(key, ids, g, len(y))[0][i]
        out = np.full((1 + len(ARMS), len(i)), np.nan)
        for fold in np.unique(f):
            t, q = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q] = predict(table, arrays, t, q, y[i[t]])
        assert np.isfinite(out).all()
        np.testing.assert_allclose(out[1], 0.5 * (out[2] + out[3]), atol=1e-12, rtol=0)
        correct = ((out >= 0.5) == y[i]).sum(1)
        assert correct[0] == old["correct"][old["panels"].index(key)][1]
        totals.append(correct.tolist())
        native.append((out[0], out[1:]))
        pred = np.tile(p, (len(ARMS), 1))
        pred[:, i] = 0.75 * p[i] + 0.25 * out[1:]
        parts.append((p, pred))
        print(key, correct, flush=True)
    standalone, _ = ps.sleep_propensity.assess(y[i], g[i], native, ARMS)
    full, ok = ps.sleep_propensity.assess(y, g, parts, ARMS)
    ok = ok and all(standalone["mixture"][metric][0] > 0 for metric in ("net", "log_gain"))
    d = dict(
        protocol="90b592c5",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        native=standalone,
        correct_order=["base", *ARMS],
        correct=totals,
        full=full,
        advance=bool(ok),
        limits="Exploratory ordering choice. The six validation partitions reuse labels.",
    )
    (REPORT / "state_sequence.json").write_text(json.dumps(d, indent=2) + "\n")


DECK_ARMS = ("both", "original", "conditional", "direct", "one_price", "aligned", "placebo")


def counts(group, deck, z, w, shift):
    i, j, k = ps.ap.neighbors(group, z, w, shift)
    within = deck[i] == deck[j]
    same = np.bincount(i, weights=k * within, minlength=len(group))
    other = np.bincount(i, weights=k * ~within, minlength=len(group))
    return np.c_[np.log(0.5 + same), np.log(0.5 + other), np.log1p(same + other)]


def contrasts(x, g, rows):
    deck = x.Deck.fillna("?").to_numpy()
    features = np.zeros((3, len(rows), 4, 9))
    for h, i, L, w, a, r, _ in ps.ap.inputs(x, g):
        known = (deck[i] != "?") & np.isin(i, rows)
        index = np.searchsorted(rows, i[known])
        up.equal(rows[index], i[known])
        delta = ps.ap.PEAK[h]
        normalized = L - ps.ap.AGE[h, a] - ps.ap.ROUTE[h, r]
        for j, (z, d) in enumerate(((L, 0), (normalized, 0), (L, 10))):
            args = (g[i[known]], deck[i[known]], z[known], w[known])
            mat = np.hstack([counts(*args, v + d) for v in (0.0, -delta, delta)])
            features[j, index, 0] = mat
            features[j, index, 1 + h] = 0.5 * mat
    return features


def expand(arrays, mat):
    X, Z, U, Q = arrays
    return X, np.column_stack((Z, mat.reshape(len(X), -1))), U, Q


def trial(variants, table, t, q, labels):
    controls = (table[0], table[1][:1])
    parent = predict(controls, variants[0], t, q, labels)
    conditional = predict(controls, variants[0], t, q, labels, "conditional")
    main = predict(controls, variants[1], t, q, labels, "conditional")
    out = [parent[1], main[1], parent[0], conditional[1], main[0]]
    for arrays in variants[2:]:
        lo, hi, w = response(arrays, t, labels, "conditional")
        out.append((lo * (1 - w) + hi * w)[q])
    return np.stack(out)


def deck_run():
    x, y, g, ids, base = age_transfer.inputs()
    rows, raw = ps.design(x, g)
    arrays = list(state_position.designs(x, rows, raw))[1]
    original, aligned, wrong = contrasts(x, g, rows)
    variants = [arrays] + [expand(arrays, z) for z in (original, original[:, :, :3], aligned, wrong)]
    i = rows[rows < len(y)]
    table = tables(x, g, rows)
    old = json.loads((REPORT / "state_sequence.json").read_text())
    native, parts, totals, comparison = [], [], [], []
    for key, p in zip(up.PANELS, base, strict=True):
        f = ps.late_transfer.inputs(key, ids, g, len(y))[0][i]
        out = np.full((1 + len(DECK_ARMS), len(i)), np.nan)
        for fold in np.unique(f):
            t, q = np.flatnonzero(f != fold), np.flatnonzero(f == fold)
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q] = trial(variants, table, t, q, y[i[t]])
        assert np.isfinite(out).all()
        correct = ((out >= 0.5) == y[i]).sum(1)
        expected = old["correct"][old["panels"].index(key)]
        up.equal(correct[[0, 2]], [expected[1], expected[0]])
        totals.append(correct.tolist())
        native.append((out[0], out[1:]))
        pred = np.tile(p, (len(DECK_ARMS), 1))
        pred[:, i] = 0.75 * p[i] + 0.25 * out[1:]
        parts.append((p, pred))
        comparison.append((out[3], out[[1]]))
        print(key, correct, flush=True)
    standalone, _ = ps.sleep_propensity.assess(y[i], g[i], native, DECK_ARMS)
    matched, _ = ps.sleep_propensity.assess(y[i], g[i], comparison, ("extra_counts",))
    full, ok = ps.sleep_propensity.assess(y, g, parts, DECK_ARMS)
    ok = ok and all(standalone["both"][metric][0] > 0 for metric in ("net", "log_gain"))
    d = dict(
        protocol="d894d514",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        native=standalone,
        matched=matched,
        correct_order=["sequence", *DECK_ARMS],
        correct=totals,
        full=full,
        advance=bool(ok),
        limits="Development labels have affected design. Full comparison includes the existing local one-way adjustments.",
    )
    (REPORT / "state_decks.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        if "--decks" in sys.argv:
            deck_run()
        else:
            run()
