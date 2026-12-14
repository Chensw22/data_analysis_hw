"""Check whether joint neighbor attributes recover held-out registration fields."""

from itertools import permutations
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.local_d14.roster_contrasts import FEES, ROOT
from experiments.local_d15.child_sleep import REPORT

SEED = 20270216
K = 32
PERMS = list(permutations(range(3)))


def load():
    fields = ["PassengerId", "HomePlanet", "Cabin", "CryoSleep", "Age", "Destination", *FEES]
    train, test = [
        pd.read_csv(ROOT / "data/official" / f"{tag}.csv", usecols=fields) for tag in ("train", "test")
    ]
    x = pd.concat((train, test), ignore_index=True)
    g = x.PassengerId.str[:4].astype(int).to_numpy()
    assert not np.intersect1d(g[: len(train)], g[len(train) :]).size
    x[["deck", "number", "side"]] = x.pop("Cabin").str.split("/", expand=True)
    x["number"] = pd.to_numeric(x.number)
    x["group"] = g
    return x, g, len(train)


def windows(x, g):
    neighbors = np.full((len(g), 6), -1, int)
    for _, frame in x.groupby(["deck", "side"]):
        assert frame.groupby("number").group.nunique().max() == 1
        assert frame.groupby("group").number.nunique().max() == 1
        lane = frame.sort_values(["number", "PassengerId"])
        people = lane.drop_duplicates("group").index.to_numpy()
        if len(people) < 7:
            continue
        centers = x.number.iloc[people].to_numpy()
        assert (np.diff(centers) > 0).all()
        j = lane.index.to_numpy()
        pos = np.searchsorted(centers, x.number.iloc[j])
        keep = (pos >= 3) & (pos < len(people) - 3)
        neighbors[j[keep]] = people[pos[keep, None] + np.array([-3, -2, -1, 1, 2, 3])]
    return neighbors


def design(x, g, neighbors, task):
    assert task not in x and "Transported" not in x

    def category(field):
        return pd.get_dummies(x[field], dummy_na=True).to_numpy(float)

    fees = x[FEES].fillna(0).to_numpy(float)
    total = fees.sum(1)
    share = fees[:, 1:3].sum(1) / np.maximum(1, total)
    asleep = x.CryoSleep.map({True: 1.0, False: 0.0}).fillna(0.5).to_numpy()
    size = np.log(np.bincount(g)[g])
    home = category("HomePlanet")
    common = [
        asleep[:, None],
        0.65 * size[:, None],
        0.9 * (total[:, None] > 0),
        np.log1p(total[:, None]) / 6,
        share[:, None],
        0.65 * home,
    ]
    if task == "Age":
        common.append(0.65 * category("Destination"))
    else:
        ages = x.Age.fillna(29).to_numpy()
        common.append(np.c_[ages / 40, 0.5 * (ages < 13), 0.5 * (ages < 25)])
    own = np.column_stack([*common, home, category("deck"), 0.45 * category("side")])
    positions = x.number.fillna(0).to_numpy()
    gap = np.log1p(abs(positions[neighbors] - positions[:, None])) / 2
    env = np.concatenate((np.column_stack(common)[neighbors], gap[:, :, None]), axis=2)
    groups = np.repeat(np.arange(len(common) + 1), [v.shape[1] for v in common] + [1])
    assert np.isfinite(own).all() and np.isfinite(env).all()
    return own, env.reshape(len(g), 2, 3, -1), groups


def candidates(g, neighbors, own, t, q):
    tree = cKDTree(own[t])
    orders = np.column_stack([g, g[neighbors]])
    bank = np.empty((len(q), K), int)
    distance = np.empty((len(q), K))
    for start in range(0, len(q), 128):
        end = min(start + 128, len(q))
        rows = q[start:end]
        d, j = tree.query(own[rows], k=384)
        ix = t[j]
        overlap = (orders[rows, None, :, None] == orders[ix][:, :, None, :]).any(axis=(2, 3))
        for b in range(len(rows)):
            valid = np.flatnonzero(~overlap[b])
            _, first = np.unique(g[ix[b, valid]], return_index=True)
            selected = valid[np.sort(first)[:K]]
            assert len(selected) == K
            bank[start + b] = ix[b, selected]
            distance[start + b] = d[b, selected] ** 2
    return bank, distance


def assignment(a, b):
    # Dot products give all nine pair costs using a short matrix per side.
    cross = a[:, None] @ b.swapaxes(-1, -2)
    best = np.maximum.reduce([cross[..., 0, j] + cross[..., 1, k] + cross[..., 2, m] for j, k, m in PERMS])
    val = (a * a).sum((1, 2, 3))[:, None] + (b * b).sum((2, 3, 4)) - 2 * best.sum(2)
    return val.clip(min=0)


def shuffled(env, groups, rng):
    # Shuffle a categorical variable as a unit, preserving valid one-hot codes.
    order = rng.random((len(env), 2, 3, groups.max() + 1)).argsort(2)
    return np.take_along_axis(env, order[:, :, :, groups], axis=2)


def distances(env, t, q, sort=False):
    if sort:
        env = np.sort(env, axis=2)
    out = np.empty(t.shape)
    for start in range(0, len(q), 256):
        ix = slice(start, start + 256)
        a, b = env[q[ix]], env[t[ix]]
        out[ix] = ((a[:, None] - b) ** 2).sum((2, 3, 4)) if sort else assignment(a, b)
    return out


def compare(g, y, p):
    right = (p.argmax(2) == y).astype(int)
    ll = np.log(p[:, np.arange(len(y)), y])
    group, ix = np.unique(g, return_inverse=True)
    scores = np.stack([right, ll])
    diff = scores[:, 1:2] - scores[:, [0, 2]]
    matrix = np.stack([np.bincount(ix, weights=r) for r in diff.reshape(-1, len(ix))]).T
    rng = np.random.default_rng(SEED + 10)
    samples = np.vstack(
        [
            rng.multinomial(len(group), np.full(len(group), 1 / len(group)), size=100) @ matrix
            for _ in range(50)
        ]
    )
    ci = np.quantile(samples, [0.025, 0.975], axis=0).reshape(2, 2, 2)
    gap = ll[1].sum() - ll[3:].sum(1)
    passed = (ci[0, 1] > 0).all() and (diff[0].sum(1) >= 0).all() and (gap > 0).sum() >= 30
    return dict(
        rows=len(y),
        orders=len(group),
        correct=right[:3].sum(1).tolist(),
        log_likelihood=ll[:3].sum(1).round(5).tolist(),
        joint_gain=diff.sum(2).round(5).tolist(),
        intervals=ci.round(5).tolist(),
        above_shuffled=int((gap > 0).sum()),
        shuffle_gap_quantiles=np.quantile(gap, [0, 0.5, 1]).round(6).tolist(),
        advance=bool(passed),
    )


def evaluate(x, g, n, near, task):
    field = x[task]
    y = (
        np.where(field.isna(), -1, np.digitize(field, [5, 13, 18, 25]))
        if task == "Age"
        else pd.factorize(field)[0]
    )
    own, env, groups = design(x.drop(columns=task), g, near, task)
    use = (near[:, 0] >= 0) & (y >= 0)
    training = np.flatnonzero(use[:n])
    q = n + np.flatnonzero(use[n:])
    t, d = candidates(g, near, own, training, q)
    print(task, "eligible", len(training), len(q), flush=True)
    eye = np.eye(y.max() + 1)
    expected = eye[y[training]].mean(0)
    labels = eye[y[t]]

    def relative(v):
        return v / np.maximum(1.0e-10, np.median(v, axis=1, keepdims=True))

    weight = relative(d)

    def estimate(v):
        score = -weight - relative(v)
        w = np.exp(score - score.max(1, keepdims=True))
        w *= K / w.sum(1, keepdims=True)
        return (np.einsum("ij,ijk->ik", w, labels) + 4 * expected) / (K + 4)

    out = [estimate(np.zeros_like(d)), estimate(distances(env, t, q)), estimate(distances(env, t, q, True))]
    rng = np.random.default_rng(SEED)
    for _ in range(31):
        out.append(estimate(distances(shuffled(env, groups, rng), t, q)))
    p = np.stack(out)
    np.testing.assert_allclose(p.sum(2), 1, rtol=0, atol=1e-12)
    assert (p > 0).all()
    result = compare(g[q], y[q], p)
    result["training"] = len(training)
    print(task, result, flush=True)
    return result


def run():
    x, g, n = load()
    near = windows(x, g)
    results = {task: evaluate(x, g, n, near, task) for task in ("Age", "Destination")}
    record = dict(
        protocol="b356305a",
        seed=SEED,
        order=["self", "joint", "sorted"],
        contrast=["joint_minus_self", "joint_minus_sorted"],
        metrics=["correct", "log_likelihood"],
        interval_order=["lower", "upper"],
        tasks=results,
        advance=any(d["advance"] for d in results.values()),
        limits="Visible registration fields only. Bootstrap intervals condition on the fitted neighbors. Windows may overlap across different queries.",
    )
    (REPORT / "neighbor_sets.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
