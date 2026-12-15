"""Transfer local offsets across F and G using donors held out jointly with each query."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import proper_scores as ps

PROTOCOL = "6d4213fa"
NAMES = ("local", "triangle", "same_number", "opposite", "shift", "reverse")
cv = ps.cv


def weights(distance):
    d = abs(distance)
    narrow = np.maximum(0, 1 - d / 9)
    broad = np.maximum(0, 1 - d / 65)
    return np.stack([narrow - (9 / 65) * broad, narrow, d == 0])


def offset(donor, ask, position, err, var):
    # Mean per booking on this deck. Padding includes the shifted control beyond the last cabin.
    length = int(position.max() + 33)
    count = np.bincount(position[donor], minlength=length)
    kernels = weights(np.arange(-64, 65))
    np.testing.assert_allclose(kernels.sum(1), [0, 9, 1], atol=1e-13)

    def convolve(data, power):
        signal = np.bincount(position[donor], weights=data, minlength=length) / np.maximum(count, 1)
        return np.stack([np.convolve(signal, k**power, "same") for k in kernels])

    full = convolve(err, 1) / (16 + convolve(var, 2))
    scores = full[:, position[ask]]
    shifted = full[0, position[ask] + 32]
    # Verify the first, middle and last requested positions by a dense passenger-level sum.
    subset = np.unique([0, len(ask) // 2, len(ask) - 1])
    for shift, result in [(0, scores), (32, shifted[None])]:
        test = weights(position[donor] - position[ask[subset], None] - shift)[: len(result)]
        expected = (test @ (err / count[position[donor]])) / (16 + (test**2) @ (var / count[position[donor]]))
        np.testing.assert_allclose(expected, result[:, subset], atol=1e-12, rtol=0)
    return scores, shifted


def panel(y, g, f, base, deck, side, position, m):
    ref = base[1 if m == 6 else 2]
    change = np.zeros((len(NAMES), len(y)))
    covered = np.zeros(len(y), int)
    for k in range(m):
        fit = np.flatnonzero((f % 3 == k % 3) & (f % m != k))
        ask = np.flatnonzero(f % m == k)
        use = (f[fit] % 6 == k % 6).astype(int)
        assert not np.intersect1d(g[fit], g[ask]).size
        for j, parent in enumerate([3, 6]):
            idx = fit[use == j]
            if len(idx):
                assert (
                    m > parent
                    and (f[idx] % parent == k % parent).all()
                    and (f[ask] % parent == k % parent).all()
                )
        p = base[use, fit]
        err, var = y[fit] - p, p * (1 - p)
        for at, other in [("F", "G"), ("G", "F")]:
            for lane in "PS":
                q = ask[(deck[ask] == at) & (side[ask] == lane)]
                covered[q] += 1
                for same in (True, False):
                    src = (deck[fit] == other) & ((side[fit] == lane) == same)
                    t = fit[src]
                    assert len(t) and len(q) and len(np.unique(g[t])) == len(np.unique(position[t]))
                    values, shifted = offset(t, q, position, err[src], var[src])
                    if same:
                        change[:3, q] = values
                        change[4, q] = shifted
                    else:
                        change[3, q] = values[0]
    cv.equal(covered, np.isin(deck, ["F", "G"]))
    change[-1] = -change[0]
    out = np.where(change == 0, ref, expit(logit(ref) + change))
    assert ((out > 0) & (out < 1)).all()
    return ref, out


def coverage(args, f, base, parts):
    """Count misses shared across all available decisions, solely for the retrospective audit."""
    x, y, g, ids = args
    n = len(y)
    with np.load(ps.tw.OUT / "replay.npz") as z:
        votes = np.vstack(list(ps.ac.sm.vote_groups(z, y, g, ids, f).values()))
    source = ps.rb.report("other_missing")
    path = ps.tw.OUT.parent / "b20f7d3c" / "combined.npz"
    assert cv.b.sha256(path) == source["sha256"]
    with np.load(path) as z:
        cv.equal(ids[:n], z["ids"])
        votes = np.vstack([votes, z["combined"]])
    missed = ~(np.isfinite(votes) & ((votes >= 0.5) == y)).any(0)
    cv.equal([len(votes), missed.sum()], [27, 663])
    hard = missed & np.all((base >= 0.5) != y, axis=0)
    paid = cv.at.profiles(x, g)[0][:n] < 4
    dev = np.stack([out[0] for _, out in parts])
    gained = hard & np.any((dev >= 0.5) == y, axis=0)
    zero = cv.at.profiles(x, g)[0][:n] == 4
    sleep = x.CryoSleep.iloc[:n].eq("True").fillna(False).to_numpy(bool)
    budget = int(n - np.ceil(0.98 * n))
    return dict(
        previous_votes=len(votes),
        partitions=len(base),
        missed=int(hard.sum()),
        solo=int((hard & (np.bincount(g)[g[:n]] == 1)).sum()),
        paid=int((hard & paid).sum()),
        paid_false_negative=int((hard & paid & (y == 1)).sum()),
        earth_zero=int((hard & zero).sum()),
        earth_zero_asleep_false_positive=int((hard & zero & sleep & (y == 0)).sum()),
        recovered_by_either=int(gained.sum()),
        required_further_fixes=max(0, int(hard.sum() - gained.sum()) - budget),
    )


def run():
    args, names, folds, base, _, _, sources = ps.references()
    x, y, g, ids = args
    n = len(y)
    f = folds[names.index("twelvefold")]
    trios = [names.index(k) for k in ("new", "sixfold", "twelvefold")]
    _, index, inv = np.unique(g[:n], return_index=True, return_inverse=True)
    for count, j in zip((3, 6, 12), trios, strict=True):
        cv.equal(folds[j], f % count)
        cv.equal(f[index][inv] % count, f % count)
    deck = x.Deck.fillna("?").to_numpy()[:n]
    side = x.Side.fillna("?").to_numpy()[:n]
    position = x.CabinNumber.fillna(-1).to_numpy(int)[:n]
    keys = x.iloc[:n].groupby(["Deck", "Side", "CabinNumber"], dropna=False).ngroup().to_numpy()
    active = np.isin(deck, ["F", "G"])
    _, idx, inv = np.unique(keys[active], return_index=True, return_inverse=True)
    cv.equal(g[:n][active][idx][inv], g[:n][active])
    cv.equal(active.sum(), 5353)
    parts = [panel(y, g[:n], f, base[trios], deck, side, position, m) for m in (6, 12)]
    stats = ps.evaluate(args, folds, ("sixfold", "twelvefold"), parts, NAMES)
    by_deck = {}
    for d in "FG":
        by_deck[d] = [ps.po.paired(y, deck == d, ref, out[0]) for ref, out in parts]
    cv.equal(
        [sum(by_deck[k][j]["net"] for k in "FG") for j in range(2)],
        [v["net"] for v in stats["primary"].values()],
    )
    ctrl = stats["order"]
    better = all(
        ctrl["local"][field][0] > ctrl[key][field][0]
        for field in ("net", "log_gain")
        for key in ("shift", "opposite")
    )
    votes = stats["unanimous"]
    change = {
        k: int(np.sum(votes["local"][k]) - np.sum(votes["baseline"][k])) for k in ("broken", "repaired")
    }
    ok = (
        stats["positive"]
        and better
        and change["repaired"] > change["broken"]
        and all(
            stats[key]["local"][field][1] > 0 for key in ("order", "block") for field in ("net", "log_gain")
        )
    )
    stats.update(
        coverage=coverage(args, f, base, parts),
        protocol=PROTOCOL,
        sources=sources,
        advance=bool(ok),
        by_deck=by_deck,
        common_change=change,
        beats_placebos=better,
        limits="Only jointly excluded bookings can supply errors. Both splits reuse development outcomes; repeated people are counted separately in common_change.",
    )
    print(stats["primary"], change, ok, flush=True)
    (cv.REPORT / "vertical_transfer.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
