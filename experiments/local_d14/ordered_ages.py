"""Transfer residuals between different bookings with the same ordered age bands."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3, late_transfer, signed_tariff, sleep_propensity
from experiments.local_d14.roster_contrasts import profiles, REPORT

ARMS = ("ordered", "pairs", "larger", "split_infant", "position_only", "infant_with_teen")
SHUFFLES = 127


def features(x, g, ids):
    assert "Transported" not in x
    age = x.Age.to_numpy(float)
    size = x.BookingSize.to_numpy(int)
    pos = np.array([int(v.split("_")[1]) - 1 for v in ids])
    np.testing.assert_array_equal(np.bincount(g)[g], size)
    assert size.max() <= 8 and ((pos >= 0) & (pos < size)).all()
    assert len(np.unique(g * 8 + pos)) == len(g)
    groups = profiles(x, g)[0]
    eligible = (groups == 4) & (size > 1)
    teenage = (age >= 13) & (age < 18)
    infant = (size == 2) & (age == 0) & (np.bincount(g, weights=teenage)[g] == 1)
    main = np.digitize(age, [5, 13, 18, 25, 100]) + 1
    separate = np.digitize(age, [1, 5, 13, 18, 25, 100]) + 1

    def key(band, rank):
        sequence = np.bincount(g, weights=band * 8**rank)[g].astype(int)
        return sequence * 8 + rank

    def index(keys, mask):
        out = np.full(len(g), -1)
        ok = eligible & mask
        out[ok] = np.unique(keys[ok], return_inverse=True)[1]
        return out

    actual = key(main, pos)
    codes = [
        index(actual, True),
        index(actual, size == 2),
        index(actual, size > 2),
        index(key(separate, pos), True),
        index((size * 8 + main) * 8 + pos, True),
        index(np.zeros(len(g)), infant),
    ]
    rng = np.random.default_rng(20270201)
    for _ in range(SHUFFLES):
        shuffled = np.lexsort((rng.random(len(g)), g))
        new_pos = np.empty_like(pos)
        new_pos[shuffled] = pos[np.lexsort((pos, g))]
        codes.append(index(key(main, new_pos), True))
    return np.stack(codes)


def panel(key, x, y, g, ids, codes):
    fold, p, _ = late_transfer.inputs(key, ids, g, len(y))
    out = np.tile(p, (len(codes), 1))
    support = np.zeros_like(codes[: len(ARMS), : len(y)], int)
    for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, fold)):
        np.testing.assert_array_equal(q, np.flatnonzero(fold == k))
        np.testing.assert_array_equal(t, np.flatnonzero(fold != k))
        assert not np.intersect1d(g[t], g[q]).size
        wt = teacher * (1 - teacher)
        residual = y[t] - teacher
        for j, code in enumerate(codes):
            valid = code[t] >= 0
            slot = code[t][valid]
            ask = q[code[q] >= 0]
            length = code.max() + 1
            delta = np.bincount(slot, weights=residual[valid], minlength=length) / (
                4 + np.bincount(slot, weights=wt[valid], minlength=length)
            )
            adj = delta[code[ask]]
            out[j, ask] = np.where(adj == 0, p[ask], expit(logit(p[ask]) + adj))
            if j < len(ARMS):
                support[j, ask] = np.bincount(slot, minlength=length)[code[ask]]
    net = ((out >= 0.5) == y).sum(1) - ((p >= 0.5) == y).sum()
    ll = np.log(np.where(y, out / p, (1 - out) / (1 - p))).sum(1)
    print(key, net[: len(ARMS)], ll[: len(ARMS)].round(2), flush=True)
    return p, out[: len(ARMS)], (support > 0).sum(1).tolist(), np.c_[net, ll]


def run():
    x, y, g, ids = booking3.load_manifest()
    codes = features(x, g, ids)
    parts = [panel(k, x, y, g, ids, codes) for k in late_transfer.PANELS]
    result, ok = sleep_propensity.assess(y, g, parts, ARMS)
    scores = np.mean([a[3] for a in parts], axis=0)
    null = scores[len(ARMS) :]
    tail = (1 + (null >= scores[0]).sum(0)) / (1 + len(null))
    print("permutation p", tail)
    d = dict(
        protocol="f54b5fbe",
        panels=late_transfer.PANELS,
        order=["mean", "lower", "upper"],
        arms=ARMS,
        train_eligible=(codes[: len(ARMS), : len(y)] >= 0).sum(1).tolist(),
        test_eligible=(codes[: len(ARMS), len(y) :] >= 0).sum(1).tolist(),
        with_matching_train_order=[v[2] for v in parts],
        results=result,
        permutation=dict(
            n=len(null),
            order=["net", "log_gain"],
            upper_tail=tail.tolist(),
            median=np.median(null, axis=0).round(4).tolist(),
        ),
        advance=bool(ok and (tail <= 0.05).all()),
        limits="Repeated development splits use the same outcomes. The permutation check tests position only.",
    )
    (REPORT / "ordered_ages.json").write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
