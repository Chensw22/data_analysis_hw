"""Learn latent age patterns from the observed roster, excluding outcomes from the clustering."""

import json
import numpy as np
import pandas as pd
from numba import njit
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import signed_tariff
from experiments.local_d14.roster_contrasts import ROOT, FEES
from experiments.local_d15 import combined_neighbors as cn
from experiments.local_d15.linear_location import cv, panels

SEED = 20270215
K = 8
C = 5
DRAWS = 128
NAMES = ("mixture", "position", "exact", "larger", "chain_one", "chain_two")


def visible():
    fields = ["PassengerId", "HomePlanet", "Cabin", "Age", *FEES]
    train, test = [
        pd.read_csv(ROOT / "data/official" / f"{tag}.csv", usecols=fields) for tag in ("train", "test")
    ]
    x = pd.concat((train, test), ignore_index=True)
    ids = x.PassengerId.to_numpy(str)
    g = x.PassengerId.str[:4].astype(int).to_numpy()
    pos = x.PassengerId.str[-2:].astype(int).to_numpy() - 1
    home = x.HomePlanet.fillna(x.HomePlanet.groupby(g).transform("first"))
    earth = (home.eq("Earth") | (home.isna() & x.Cabin.str[0].isin(["F", "G"]))).to_numpy(bool)
    size = np.bincount(g)[g]
    cv.equal(np.bincount(g, weights=earth)[g][earth], size[earth])
    no_bill = x[FEES].sum(axis=1).eq(0).to_numpy()
    age = x.Age.to_numpy(float)
    band = np.where(np.isfinite(age), np.digitize(age, [5, 13, 18, 25]), -1)
    groups, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(groups)) % 5)[code]
    boards = []
    for m in range(2, 9):
        i = np.flatnonzero(earth & (size == m))
        rows = i[np.lexsort((pos[i], g[i]))].reshape(-1, m)
        cv.equal(pos[rows], np.tile(np.arange(m), (len(rows), 1)))
        assert (np.ptp(g[rows], axis=1) == 0).all()
        boards.append((rows, band[rows], fold[rows[:, 0]]))
    return boards, earth & (size > 1) & no_bill, g, ids, len(train)


@njit
def sample(age, prior, seed):
    np.random.seed(seed)
    n, m = age.shape
    z = np.random.randint(0, K, n)
    counts = np.full(K, 1.0 / K)
    alpha = np.empty((K, m, C))
    alpha[:] = prior
    total = np.ones((K, m))

    def update(row, k, step):
        counts[k] += step
        for j in range(m):
            a = age[row, j]
            if a >= 0:
                alpha[k, j, a] += step
                total[k, j] += step

    for i in range(n):
        update(i, z[i], 1.0)
    labels = np.empty((DRAWS, n), np.int32)
    frequencies = np.empty((DRAWS, K))
    response = np.empty((DRAWS, K, m, C))
    for tick in range(256 + 4 * DRAWS):
        for i in np.random.permutation(n):
            update(i, z[i], -1.0)
            prob = counts.copy()
            for j in range(m):
                a = age[i, j]
                if a >= 0:
                    prob *= alpha[:, j, a] / total[:, j]
            u = np.random.random() * prob.sum()
            k = 0
            while k < K - 1 and u > prob[k]:
                u -= prob[k]
                k += 1
            z[i] = k
            update(i, k, 1.0)
        if tick >= 256 and tick % 4 == 3:
            b = (tick - 256) // 4
            labels[b] = z
            frequencies[b] = counts / (n + 1)
            for j in range(m):
                for c in range(C):
                    response[b, :, j, c] = alpha[:, j, c] / total[:, j]
    return labels, frequencies, response


def chains(age, seed):
    counts = 1 + np.bincount(age[age >= 0], minlength=C)
    prior = counts / counts.sum()
    draws = [sample(age, prior, seed + d) for d in (0, 10000)]
    z, w, p = (np.concatenate(x) for x in zip(*draws, strict=True))
    np.testing.assert_allclose(w.sum(1), 1)
    np.testing.assert_allclose(p.sum(3), 1)
    return prior, z, w.ravel(), p.reshape(-1, age.shape[1], C)


def unmask(age, asked, seed):
    prior, _, w, p = chains(age, seed)
    out = np.empty((3, *asked.shape, C))
    out[0] = prior
    for j in range(age.shape[1]):
        obs = age[:, j]
        out[1, :, j] = (np.bincount(obs[obs >= 0], minlength=C) + prior) / (1 + (obs >= 0).sum())
        weights = np.broadcast_to(w, (len(asked), len(w))).copy()
        for h in range(age.shape[1]):
            if h != j:
                valid = asked[:, h] >= 0
                weights[valid] *= p[:, h, asked[valid, h]].T
        out[2, :, j] = weights @ p[:, j] / weights.sum(1, keepdims=True)
    np.testing.assert_allclose(out.sum(3), 1)
    return out


def auxiliary(boards, active, n):
    loss = np.zeros((3, len(active)))
    right = np.zeros_like(loss, dtype=bool)
    known = np.zeros(len(active), bool)
    for rows, age, f in boards:
        m = age.shape[1]
        for k in np.unique(f):
            query = f == k
            predict = unmask(age[~query], age[query], SEED + 10 * m + k)
            a, b = np.where(age[query] >= 0)
            q = rows[query][a, b]
            actual = age[query][a, b]
            loss[:, q] = -np.log(predict[:, a, b, actual])
            right[:, q] = predict[:, a, b].argmax(-1) == actual
            known[q] = True

    def score(q):
        delta = (loss[1, q] - loss[:, q]).sum(1)
        return dict(n=int(q.sum()), correct=right[:, q].sum(1).tolist(), log_gain=delta.round(5).tolist())

    i = known & active
    test = np.arange(len(active)) >= n
    return dict(all=score(i), train=score(i & ~test), test=score(i & test))


def assignments(boards, active, n):
    draws = np.full((2 * DRAWS, n), -1, int)
    seat, exact = np.full((2, n), -1, int)
    for rows, age, _ in boards:
        m = age.shape[1]
        labels = chains(age, SEED + 10 * m + 7)[1]
        pat = np.unique(age, axis=0, return_inverse=True)[1]
        a, b = np.where((rows < n) & active[rows])
        i = rows[a, b]
        draws[:, i] = (m * K + labels[:, a]) * 8 + b
        seat[i] = m * 8 + b
        exact[i] = (m * len(active) + pat[a]) * 8 + b
    idx = np.flatnonzero(active[:n])
    assert (draws[:, idx] >= 0).all() and len(idx) == 858
    return (
        idx,
        draws[:, idx],
        np.unique(seat[idx], return_inverse=True)[1],
        np.unique(exact[idx], return_inverse=True)[1],
    )


def update(codes, train, query, residual, w, base):
    code = np.atleast_2d(codes)
    k = code.max() + 1
    slots = code + k * np.arange(len(code))[:, None]
    keys = slots[:, train].ravel()

    def total(values):
        return np.bincount(keys, weights=np.tile(values, len(code)), minlength=k * len(code))[slots[:, query]]

    delta = total(residual) / (4 + total(w))
    return expit(logit(base) + delta)


def transfer(x, y, g, ids, base, reference, boards, active):
    n = len(y)
    i, draws, seat, exact = assignments(boards, active, n)
    big = x.BookingSize.to_numpy()[i] >= 3
    mapping = np.full(n, -1)
    mapping[i] = np.arange(len(i))
    changes = []
    for ix, (panel, f, _) in enumerate(panels(y, g, ids, base)):
        original = reference[ix]
        dest = np.tile(original, (len(NAMES), 1))
        dest[:, i] = np.nan
        key = "new" if panel == "sixfold" else panel
        for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            take = active[t]
            rows = q[active[q]]
            a, b = mapping[t[take]], mapping[rows]
            p = teacher[take]
            args = a, b, y[t[take]] - p, p * (1 - p), original[rows]
            samples = update(draws, *args)
            chain = samples.reshape(2, DRAWS, -1).mean(1)
            pooled = chain.mean(0)
            dest[:, rows] = np.vstack(
                [
                    pooled,
                    update(seat, *args),
                    update(exact, *args),
                    np.where(big[b], pooled, original[rows]),
                    chain,
                ]
            )
        assert np.isfinite(dest).all()
        changes.append((original, dest))
    score = cv.up.sleep_propensity.assess
    previous, ok = score(y, g, changes[:-1], NAMES)
    last, _ = score(y, g, changes[-1:], NAMES)
    results = np.stack([d[1] for d in changes], axis=1)
    right = (results >= 0.5) == y
    hard = ~right.any(1)
    before = ((reference >= 0.5) != y).all(0)
    assert before.sum() == 895
    passed = (
        ok and all(last["mixture"][m][0] > 0 for m in ("net", "log_gain")) and hard[0].sum() < before.sum()
    )
    agree = all(previous[chain]["net"][0] > 0 for chain in NAMES[-2:])
    print(right.sum(2), hard.sum(1), passed and agree)
    return dict(
        methods=NAMES,
        previous=previous,
        sixfold=last,
        correct=right.sum(2).tolist(),
        order=["mean", "lower", "upper"],
        common=hard.sum(1).tolist(),
        recovered=(before & ~hard).sum(1).tolist(),
        added=(~before & hard).sum(1).tolist(),
        max_chain_difference=float(abs(results[-2] - results[-1]).max()),
        advance=bool(passed and agree),
    )


def run():
    boards, active, groups, names, n = visible()
    aux = auxiliary(boards, active, n)
    print(aux, flush=True)
    potential = aux["all"]
    passed = potential["log_gain"][2] > 0 or potential["correct"][2] > potential["correct"][1]
    result = dict(
        protocol="9d86a6d6",
        seed=SEED,
        age_methods=["frequency", "position", "mixture"],
        auxiliary=aux,
        age_screen=passed,
        train=int(active[:n].sum()),
        test=int(active[n:].sum()),
        limits="Only visible age information enters cluster assignments. Prediction changes are estimated from other training orders. Development labels were reused.",
    )
    if passed:
        x, y, g, ids, base = cv.at.inputs()
        cv.equal(groups, g)
        cv.equal(names, ids)
        cv.equal(len(y), n)
        cv.equal(active, (cv.at.profiles(x, g)[0] == 4) & x.BookingSize.gt(1).to_numpy())
        reference = cn.combine(x, y, g, ids, base)[0][-1]
        result["transport"] = transfer(x, y, g, ids, base, reference, boards, active)
    (cv.REPORT / "latent_ages.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
