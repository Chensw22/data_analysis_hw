"""Service usage in adjacent cabins as a booking-held correction for parties."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.fmixed_d14.run import inner_teacher
from experiments.local_d14 import f_density as parent
from experiments.local_d14.f_density import (
    CACHE,
    PANELS,
    WIDTH,
    LIMIT,
    RADII,
    score,
    profiles,
    choose,
    odds,
    paired,
    sha256,
    save,
    compare,
    evaluate,
    align,
)
from experiments.local_d14.roster_contrasts import FEES

SOURCE = CACHE / "f_density.npz"
PENALTY = 8
FEATURES = ("G_vr", "F_vr", "F_balance")


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            p = z["chosen" if k == "mixed" else k]
            hard &= (p[: len(y)] >= 0.5) != y
            refs[k] = p
    assert hard.sum() == 787
    return x, y, g, ids, refs, hard, blocks


def inputs(x, g):
    cell = profiles(x, g)[0]
    deck = x.Deck.fillna("?").to_numpy()
    side = x.Side.fillna("?").to_numpy()
    pos = x.CabinNumber.to_numpy(float)
    party = np.bincount(g)[g] > 1
    target = party & (((deck == "G") & (cell == 4)) | (cell == 0))
    # On these decks every known booking is localized to one cabin per deck.
    for d in ("F", "G"):
        i = np.flatnonzero(deck == d)
        assert np.all(np.isfinite(pos[i]) & np.isin(side[i], ("P", "S")))
        index = pd.DataFrame(dict(g=g[i], p=pos[i], s=side[i]))
        assert (index.groupby("g")[["p", "s"]].nunique() == 1).all().all()
        assert (index.groupby(["s", "p"]).g.nunique() == 1).all()
    bill = x[FEES].fillna(0).to_numpy(float)
    vr = (bill[:, 4] > 0).astype(float)
    balance = np.sign(bill[:, 1:3].sum(1) - bill[:, [0, 3, 4]].sum(1))
    return deck, side, pos, target, vr, balance


def design(data, ref=None):
    deck, side, pos, target, vr, balance = data
    radius = RADII[:LIMIT, None]
    result = np.zeros((3, LIMIT, len(deck)))
    use = np.ones(len(deck), bool) if ref is None else ref
    for h, (d, value) in enumerate([("G", vr), ("F", vr), ("F", balance)]):
        pool = (deck == d) & use
        center = value[pool].mean()
        eligible = target & (deck == d)
        for s in ("P", "S"):
            q = np.flatnonzero(eligible & (side == s))
            j = np.flatnonzero(pool & (side == s))
            j = j[np.argsort(pos[j])]
            prefix = np.r_[0, np.cumsum(value[j] - center)]

            def mass(lo, hi):
                return prefix[np.searchsorted(pos[j], hi, side="right")] - prefix[np.searchsorted(pos[j], lo)]

            result[h][:, q] = mass(pos[q] - radius, pos[q] + radius) - mass(pos[q], pos[q])
        v = result[h][:, eligible]
        result[h][:, eligible] = (v - v.mean(1, keepdims=True)) / v.std(1, keepdims=True)
    return np.clip(result, -2, 2)


def fit(z, blocks, n, penalty=PENALTY, restrict=None):
    values, selected = {}, {}
    for key, t, q, d, w in blocks:
        mask = np.zeros(z.shape[-1], bool)
        mask[t] = True
        a = z if restrict is None else design(restrict, mask)
        inc, r = choose(a, t, q, d, w, penalty)
        selected.setdefault(key, []).append(r.tolist())
        values.setdefault(key, np.full(z.shape[-1], np.nan))[q] = inc.sum(0)
    return (align(values, n), values["full"][n:]), selected


def alternate(x, g, y, blocks):
    cell, table = profiles(x, g)
    mat = pd.get_dummies(table, dummy_na=True, dtype=float).to_numpy(float)
    fields = np.c_[mat, x[FEES].fillna(0).to_numpy(float), cell]
    for key, t, q, _, _ in blocks:
        p = inner_teacher(fields, g, y, t)[t]
        yield key, t, q, y[t] - p, p * (1 - p)


def rotate(data, z, blocks, y, refs, expected):
    # A single offset per lane, rotating whole cabin profiles to keep parties together.
    seed = 20261231
    rng = np.random.default_rng(seed)
    deck, side, pos, target, _, _ = data
    ix = np.flatnonzero(target[: len(y)])
    inv = np.full(len(deck), -1)
    inv[ix] = np.arange(len(ix))
    active = []
    for key, t, q, d, w in blocks:
        if key in ("fresh", "alt", "third", "block"):
            use = inv[t] >= 0
            active.append((key, inv[t[use]], inv[q][inv[q] >= 0], d[use], w[use]))
    order = np.tile(np.arange(len(ix)), (1000, 1))
    for d in ("G", "F"):
        for s in ("P", "S"):
            i = np.flatnonzero((side[ix] == s) & (deck[ix] == d))
            _, first, slot = np.unique(pos[ix[i]], return_index=True, return_inverse=True)
            shift = rng.integers(0, len(first), size=(len(order) - 1, 1))
            order[1:, i] = i[first[(slot + shift) % len(first)]]
    rows = {k: [] for k in PANELS}
    for sample in np.array_split(order, 50):
        v = z[:, :, ix][:, :, sample].transpose(2, 0, 1, 3).reshape(-1, LIMIT, len(ix))
        pred = {}
        for key, t, q, d, w in active:
            inc, _ = choose(v, t, q, d, w, PENALTY)
            pred.setdefault(key, np.full(sample.shape, np.nan))[:, q] = inc.reshape(len(sample), 3, -1).sum(1)
        for k, delta in dict(
            mixed=(pred["fresh"] + pred["alt"]) * 0.5,
            aligned=pred["fresh"],
            third=pred["third"],
            block=pred["block"],
        ).items():
            a = odds(refs[k][ix])
            b = a + delta
            net = ((b >= 0) == y[ix]).sum(1) - ((a >= 0) == y[ix]).sum()
            ll = (np.logaddexp(0, a) - np.logaddexp(0, b) + delta * y[ix]).sum(1)
            rows[k].append(np.c_[net, ll.round(3)])
    hits = {}
    for k, v in rows.items():
        m = np.vstack(v)
        np.testing.assert_array_equal(m[0], expected[k])
        hits[k] = m[1:] >= m[0]
    hits["all_four"] = np.logical_and.reduce(list(hits.values()))
    return dict(
        seed=seed, repeats=len(order) - 1, at_least_observed={k: h.sum(0).tolist() for k, h in hits.items()}
    )


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    data = inputs(x, g)
    target = data[3]
    z = design(data)
    main, radii = fit(z, blocks, n)
    validation = evaluate(y, g, refs, hard, main)
    for k, src in (("aligned", "fresh"), ("third", "third"), ("block", "block")):
        row = validation[k]
        row["by_fold"] = [
            compare(y, refs[k], main[0][k], q)["net"] for tag, _, q, _, _ in blocks if tag == src
        ]
        assert sum(row["by_fold"]) == row["net"]
    validation["block"]["block_interval"] = paired(
        (g[:n] - 1) // WIDTH, y, refs["block"][:n], main[0]["block"]
    )["interval"]
    remaining = hard.copy()
    for k in PANELS:
        remaining &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
    controls = {f"penalty_{v}": fit(z, blocks, n, v)[0] for v in (4, 12, 16, 24, 32)}
    for i, k in enumerate(FEATURES):
        controls[k] = fit(z[i : i + 1], blocks, n)[0]
    controls["labeled_only"] = fit(design(data, np.arange(len(ids)) < n), blocks, n)[0]
    controls["training_only"] = fit(z, blocks, n, restrict=data)[0]
    rotation = rotate(data, z, blocks, y, refs, score(y, refs, main))
    print("rotated", rotation, flush=True)
    controls["ranked_teacher"] = fit(z, alternate(x, g, y, blocks), n)[0]
    report = dict(
        method="Multiple-person Earth bookings. On G with no positive charge use nearby frequency of VR spending. On F with charges use VR and sign of FoodCourt+ShoppingMall minus the other three fees. Center values on each deck. Sum on the same side excluding the entire cabin, standardize per feature and radius among targets, clip at +/-2. Select each radius from 1..15 by squared inner gradient over penalized curvature. Sum logit steps with penalty 8.",
        limits="Exploratory after about 800 comparisons over populations and neighborhood fields plus weighting, radius and penalty comparisons on these labels. The main feature uses the unlabeled roster. Rotations move whole cabins independently along each lane and reselect radii, but do not repeat feature selection. Restricted indices keep normalization over all target rows. The alternate teacher replaces only the new correction residuals, using service ranks and party features. All splits reuse passengers.",
        parent_sha256=sha256(SOURCE),
        features=FEATURES,
        selected_radii=radii,
        rows=dict(
            train=int(target[:n].sum()),
            test=int(target[n:].sum()),
            orders=int(len(np.unique(g[:n][target[:n]]))),
            prior_common=int(hard.sum()),
            covered=int((hard & target[:n]).sum()),
            still_wrong=int(remaining.sum()),
        ),
        validation=validation,
        score_fields=["net", "log_gain"],
        controls={k: score(y, refs, p) for k, p in controls.items()},
        rotation=rotation,
    )
    save("nearby_services", ids, y, g, refs, target, main, report, keys=PANELS)
    for k, row in validation.items():
        print(
            k, row.get("correct"), row["net"], row["log_gain"], row["orders"]["interval"], row.get("by_fold")
        )
    print(report["rows"], report["test"])
    for k in ("labeled_only", "training_only", "ranked_teacher"):
        print(k, report["controls"][k])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
