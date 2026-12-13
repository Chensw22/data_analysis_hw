"""Cross-fit a G-deck solo neighborhood and an F/G charge comparison."""

import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14.payer_pair import KEYS, parent, save
from experiments.local_d14.roster_contrasts import (
    CACHE,
    FEES,
    budgets,
    profiles,
    odds,
    align,
    signals,
    combine,
    score,
    evaluate,
    sha256,
)

PARENT = CACHE / "second_fares.npz"
RADII = np.arange(1, 33)


def solo_fields(x, cell, ref=None):
    single = x.BookingSize.eq(1).to_numpy(bool)
    deck = x.Deck.eq("G").fillna(False).to_numpy(bool)
    side = x.Side.fillna("?").to_numpy()
    pos = x.CabinNumber.to_numpy()
    target = single & deck & (cell == 4)
    pool = deck if ref is None else deck & ref
    rate = single[pool].mean()
    z = np.zeros((len(RADII), len(x)))
    for s in ("P", "S"):
        i = np.flatnonzero(target & (side == s))
        j = np.flatnonzero(pool & (side == s))
        j = j[np.argsort(pos[j])]
        prefix = np.r_[0, np.cumsum(single[j] - rate)]

        def mass(lo, hi):
            b = np.searchsorted(pos[j], hi, side="right")
            a = np.searchsorted(pos[j], lo)
            return prefix[b] - prefix[a]

        z[:, i] = mass(pos[i] - RADII[:, None], pos[i] - 1) + mass(pos[i] + 1, pos[i] + RADII[:, None])
    v = z[:, target]
    z[:, target] = np.clip((v - v.mean(1)[:, None]) / v.std(1)[:, None], -2, 2)
    return z, target


def charges(x, g, cell, radius=2, ref=None, offset=0, smooth=4, weighted=True):
    a = x[FEES].to_numpy(float)
    total = a.sum(1)
    amount = total + offset * (a > 0).sum(1)
    deck = x.Deck.fillna("?").to_numpy()
    active = (cell < 2) & np.isin(deck, ("F", "G")) & np.isfinite(total)
    ix = np.flatnonzero(active)
    idx = ix if ref is None else ix[ref[ix]]
    idx = idx[np.argsort(amount[idx])]
    begin = np.searchsorted(amount[idx], amount[ix] - radius)
    end = np.searchsorted(amount[idx], amount[ix] + radius, side="right")
    same = np.zeros(len(g))
    other = np.zeros(len(g))
    for j in range((end - begin).max(initial=0)):
        use = begin + j < end
        center = ix[use]
        nbr = idx[begin[use] + j]
        valid = g[center] != g[nbr]
        same[center] += valid & (deck[center] == deck[nbr])
        other[center] += valid & (deck[center] != deck[nbr])
    z = np.maximum(0, np.log((other + smooth) / (same + smooth)))
    if weighted:
        z[ix] *= 0.5 + a[ix][:, [0, 3, 4]].sum(1) / total[ix]
    return z, active


def choose(features, t, q, grad, w, penalty):
    v = features[..., t]
    a = v @ grad
    d = penalty + (v * v) @ w
    best = np.argmax(a * a / d, axis=-1)
    row = np.arange(len(features))
    return features[row, best][:, q] * (a / d)[row, best, None], RADII[best]


def fit(x, g, cell, n, blocks, fields, charge, mode="all", penalty=16):
    panels = {}
    radii = {}
    for key, t, q, grad, w in blocks:
        if mode == "training":
            ref = np.zeros(len(x), bool)
            ref[t] = True
            fields = solo_fields(x, cell, ref)[0]
            charge = charges(x, g, cell, ref=ref)[0]
        solo, r = choose(fields[None], t, q, grad, w, penalty)
        radii.setdefault(key, []).append(int(r[0]))
        v = charge[t]
        bill = charge[q] * (v @ grad) / (penalty + v**2 @ w)
        dest = panels.setdefault(key, np.full((2, len(x)), np.nan))
        dest[:, q] = np.vstack([solo, bill])
    out = {}
    for i, k in enumerate(["solo", "charges"]):
        out[k] = align({s: d[i] for s, d in panels.items()}, n), panels["full"][i, n:]
    out["joint"] = combine(out["solo"], out["charges"], np.add)
    return out, radii


def permutations(ix, groups, features, y, g, refs, blocks, expect, adaptive):
    # Shuffle whole neighborhood profiles together, then reselect the radius on each outer training fold.
    inverse = np.full(len(g), -1)
    inverse[ix] = np.arange(len(ix))
    small = []
    for key, t, q, grad, w in blocks:
        if key in ("fresh", "alt", "third"):
            keep = inverse[t] >= 0
            small.append((key, inverse[t[keep]], inverse[q][inverse[q] >= 0], grad[keep], w[keep]))
    rand = np.random.default_rng(20261226)
    slots = [np.flatnonzero(groups[ix] == value) for value in np.unique(groups[ix])]
    draws = 1000
    order = np.tile(np.arange(len(ix)), (draws, 1))
    for j in slots:
        order[:, j] = rand.permuted(order[:, j], axis=1)
    order[0] = np.arange(len(ix))
    results = {k: [] for k in KEYS}
    for batch in np.array_split(order, 40):
        design = features[:, ix][:, batch].transpose(1, 0, 2)
        panels = {}
        for key, t, q, grad, w in small:
            if adaptive:
                d = choose(design, t, q, grad, w, 16)[0]
            else:
                a = design[:, 0, t]
                d = design[:, 0, q] * ((a @ grad) / (16 + a**2 @ w))[:, None]
            panels.setdefault(key, np.full(batch.shape, np.nan))[:, q] = d
        for k, v in dict(
            mixed=(panels["fresh"] + panels["alt"]) / 2, aligned=panels["fresh"], third=panels["third"]
        ).items():
            assert np.isfinite(v).all()
            eta = odds(refs[k][ix])
            sign = np.where(y[ix], -1, 1)
            diff = ((eta + v >= 0) == y[ix]).sum(1) - ((eta >= 0) == y[ix]).sum()
            gain = np.logaddexp(0, sign * eta).sum() - np.logaddexp(0, sign * (eta + v)).sum(1)
            results[k].append(np.c_[diff, np.round(gain, 3)])
    hits = {}
    for k, values in results.items():
        a = np.vstack(values)
        np.testing.assert_array_equal(a[0], expect[k])
        hits[k] = a[1:] >= a[0]
    hits["all_three"] = np.logical_and.reduce(list(hits.values()))
    return {k: v.sum(0).tolist() for k, v in hits.items()}


def run():
    x, y, g, ids, refs, common, blocks = parent(PARENT)
    n = len(y)
    cell = profiles(x, g)[0]
    hard = common & np.all([(refs[k][:n] >= 0.5) != y for k in KEYS], axis=0)
    assert hard.sum() == 850
    fields, solo = solo_fields(x, cell)
    z, eligible = charges(x, g, cell)
    assert not (solo & eligible).any()
    out, radii = fit(x, g, cell, n, blocks, fields, z)
    report = dict(
        method="On unbilled solo Earth G passengers, sum the centered solo indicator over G passengers of the same side at nonzero distances up to r. Standardize among target passengers and clip to [-2,2]. Select r from 1..32 by the largest squared inner gradient over penalized curvature in each outer training set. For complete Earth F/G payers, within two units of total on other orders, use positive log((other deck count+4)/(same deck count+4)) times (0.5+personal service share). Both fits use penalty 16.",
        limits="Uses the full unlabeled roster. Training-index-only and labeled-index-only checks retain normalization over all solo targets. Exploratory search included 288 spatial definitions plus different amount indices, widths, weights and smoothing. Permutations control the radius selection within the selected spatial definition only. The same outcomes were reused. Legacy omits 161 passengers. Alternate covers all 8,693. The 850 prior common errors are diagnostic only.",
        source_sha256=sha256(PARENT),
        selected_radii=radii,
        score_fields=["net", "log_gain"],
        validation={},
        counts={},
        neighborhood_index={},
        sensitivity={},
    )
    for name, mask in dict(solo=solo, charges=z > 0, joint=solo | (z > 0)).items():
        report["counts"][name] = dict(
            train=int(mask[:n].sum()), test=int(mask[n:].sum()), prior_common=int((hard & mask[:n]).sum())
        )
        result = evaluate(y, g, refs, hard, out[name])
        report["validation"][name] = result
        print(name, [(v["net"], v["common"]["fixed"], v.get("correct")) for v in result.values()], flush=True)
    for mode in ("labeled", "training"):
        ref = np.arange(len(g)) < n
        cand, rr = fit(
            x, g, cell, n, blocks, solo_fields(x, cell, ref)[0], charges(x, g, cell, ref=ref)[0], mode
        )
        report["neighborhood_index"][mode] = dict(
            selected=rr, scores={k: score(y, refs, v) for k, v in cand.items()}
        )
        print(mode, report["neighborhood_index"][mode]["scores"]["joint"], flush=True)
    for label, v in dict(
        **{f"radius_{i}": fields[i - 1] for i in (4, 8, 11, 16, 24, 32)},
        **{f"width_{i}": charges(x, g, cell, radius=i)[0] for i in (1, 2, 3, 4)},
        rounding=charges(x, g, cell, offset=0.5)[0],
        plain=charges(x, g, cell, weighted=False)[0],
    ).items():
        report["sensitivity"][label] = score(y, refs, signals(v, blocks, n, 16))
    for penalty in (8, 24, 32):
        both = fit(x, g, cell, n, blocks, fields, z, penalty=penalty)[0]["joint"]
        report["sensitivity"][f"penalty_{penalty}"] = score(y, refs, both)
    group = (
        1000 * x.Side.eq("S").fillna(False).to_numpy(int)
        + 100 * x.Destination.eq("TRAPPIST-1e").fillna(False).to_numpy(int)
        + 10 * x.CryoSleep.eq("True").fillna(False).to_numpy(int)
        + x.CabinNumber.fillna(-1).to_numpy() // 250
    )
    total, count, _, _ = budgets(x, g, cell)
    bucket = 100 * cell + 10 * np.minimum(np.nan_to_num(total) // 500, 6) + count
    report["permutations"] = dict(
        method="Count draws reaching each observed gain after shuffling solo profiles within side, cabin number // 250, TRAPPIST-1e status and sleep status, or charge signals within deck, 500-unit bill bin capped at 6 and positive item count. Refit on each draw.",
        seed=20261226,
        repeats=999,
        solo=permutations(
            np.flatnonzero(solo[:n]), group, fields, y, g, refs, blocks, score(y, refs, out["solo"]), True
        ),
        charges=permutations(
            np.flatnonzero(eligible[:n]),
            bucket,
            z[None],
            y,
            g,
            refs,
            blocks,
            score(y, refs, out["charges"]),
            False,
        ),
    )
    print(report["permutations"], flush=True)
    save("neighborhoods", ids, y, g, refs, solo | (z > 0), out["joint"], report)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
