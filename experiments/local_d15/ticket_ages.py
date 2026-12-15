"""Reconstruct each masked age band from unordered public composition frequencies."""

from itertools import permutations
import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.bills_d14 import fare_source
from experiments.local_d15 import source_strata as ss

jf, ap = ss.jf, ss.ap
PROTOCOL = "92e185b7"
SEED = 20270327
NAMES = ("slot", "source", "unordered", "official", "ordered")
CACHE = ss.CACHED.parents[1] / PROTOCOL / "bands.npz"
CUTS = [5, 13, 18, 25]
equal = np.testing.assert_array_equal


def band(age):
    return np.where(np.isnan(age), 5, np.digitize(age, CUTS))


def historical():
    a = fare_source.source()
    a["bucket"] = band(a.age.to_numpy())
    # Each record used here is an unordered count profile. No member identifiers are retained.
    a = a[a.party.between(2, 8)]
    tickets = a.groupby(["ticket", "pclass", "party"]).bucket.agg(lambda q: tuple(sorted(q)))
    out = {}
    for (_, c, m), values in tickets.items():
        if len(values) == m:
            out.setdefault((3 - int(c), int(m)), []).append(values)
    return {key: np.asarray(rows) for key, rows in out.items()}


def visible():
    cols = ["PassengerId", "HomePlanet", "Age"]
    train, test = [
        pd.read_csv(jf.ROOT / "data/official" / (s + ".csv"), usecols=cols) for s in ("train", "test")
    ]
    frame = pd.concat([train, test], ignore_index=True)
    assert set(frame.columns) == set(cols)
    ids = frame.PassengerId.to_numpy(str)
    g = frame.PassengerId.str[:4].astype(int).to_numpy()
    slot = frame.PassengerId.str[-2:].astype(int).to_numpy() - 1
    size = np.bincount(g)[g]
    home = frame.HomePlanet.groupby(g).transform("first")
    assert (home.fillna("?") == frame.HomePlanet.fillna(home).fillna("?")).all()
    h = pd.Categorical(home, categories=ap.HOME).codes
    group, inv = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(group)) % 5)[inv]
    return ids, g, slot, size, h, fold, band(frame.Age.to_numpy()), len(train)


def normalize(v):
    return v / v.sum(-1, keepdims=True)


def emission(templates, base):
    table = np.vstack([0.8 * np.eye(5) + 0.2 * base, base])
    return table[templates]


def unordered(templates, base, peers, verify=False):
    people, weights = np.unique(np.sort(templates, axis=1), axis=0, return_counts=True)
    observed, inv = np.unique(np.sort(peers, axis=1), axis=0, return_inverse=True)
    prob = emission(people, base)
    nt, m, _ = prob.shape
    table = np.concatenate([prob, np.ones((nt, m, 1))], axis=2)
    states = {0: np.ones((len(observed), nt))}
    for step, column in enumerate(observed.T):
        nxt = {}
        for j in range(m):
            L = table[:, j, column].T / (m - step)
            bit = 1 << j
            for mask, v in states.items():
                if not mask & bit:
                    nxt[mask | bit] = nxt.get(mask | bit, 0) + v * L
        states = nxt
    mass = np.stack([states[(1 << m) - 1 - (1 << j)] for j in range(m)], axis=2)
    joint = (mass * weights[None, :, None]).reshape(len(observed), -1) @ prob.reshape(-1, 5)
    if verify:
        # Enumerate all assignments for a held observation and each source profile.
        perms = np.asarray(list(permutations(range(m))))
        direct = np.zeros(5)
        for k, freq in enumerate(weights):
            prob_peer = table[k, perms[:, :-1], observed[0]].prod(1)
            direct += freq * prob_peer @ prob[k, perms[:, -1]] / len(perms)
        np.testing.assert_allclose(direct, joint[0], atol=1e-12, rtol=1e-10)
    return normalize(joint)[inv], normalize(weights @ prob.mean(1))


def positions(ages):
    m = ages.shape[1]
    j = np.broadcast_to(np.arange(m), (m, m))[~np.eye(m, dtype=bool)].reshape(m, m - 1)
    return ages[:, j].reshape(-1, m - 1)


def estimates(train, query, history, base, check):
    m = query.shape[1]
    alpha = 5 * base
    slot = normalize(np.stack([np.bincount(col, minlength=6)[:5] + alpha for col in train.T]))
    prior = np.tile(slot, (len(query), 1))
    peers = positions(query)
    post, mean = unordered(history, base, peers, check)
    source = normalize(prior * post / mean)
    if not len(train):
        return np.stack([prior, source, post, prior, prior])
    cur, default = unordered(train, base, peers)
    donor = normalize(prior * cur / default)
    ordered = np.empty_like(prior)
    freq = emission(train, base)
    for j in range(m):
        prob = np.ones((len(query), len(train)))
        for other in range(m):
            if other == j:
                continue
            known = query[:, other] != 5
            prob[known] *= freq[:, other, query[known, other]].T
        ordered[j::m] = normalize(prob @ freq[:, j])
    if check:
        for j in range(m):
            alternate = query.copy()
            alternate[:, j] = (alternate[:, j] + 1) % 6
            equal(peers[j::m], positions(alternate)[j::m])
    return np.stack([prior, source, post, donor, ordered])


def score(mask, p, age):
    i = np.flatnonzero(mask)
    values = p[:, i]
    logp = np.log(values[:, np.arange(len(i)), age[i]])
    hits = (values.argmax(-1) == age[i]).astype(int)
    return dict(n=len(i), correct=hits.sum(1).tolist(), log_gain=(logp - logp[0]).sum(1).round(5).tolist())


def intervals(mask, p, g, age):
    i = np.flatnonzero(mask)
    vals = p[:, i]
    hit = (vals.argmax(-1) == age[i]).astype(int)
    ll = np.log(vals[:, np.arange(len(i)), age[i]])
    diff = np.r_[hit[1:] - hit[0], ll[1:] - ll[0]]
    orders, ix = np.unique(g[i], return_inverse=True)
    sums = np.stack([np.bincount(ix, weights=a) for a in diff], axis=1)
    rng = np.random.default_rng(SEED + 1)
    draws = np.vstack([sums[rng.integers(len(orders), size=(100, len(orders)))].sum(1) for _ in range(100)])
    return np.quantile(draws, [0.025, 0.975], axis=0).T.reshape(2, len(NAMES) - 1, 2).round(3)


def run():
    ids, g, slot, size, h, fold, age, n = visible()
    source = historical()
    p = np.full((len(NAMES), len(g), 5), np.nan)
    coverage = {}
    matched = eligible = 0
    rng = np.random.default_rng(SEED + 2)
    shuffled = np.zeros(999, dtype=int)
    for home in range(3):
        for m in range(2, 9):
            idx = np.flatnonzero((h == home) & (size == m))
            if not len(idx):
                continue
            history = source[home, m]
            rows = idx[np.lexsort((slot[idx], g[idx]))].reshape(-1, m)
            equal(slot[rows], np.tile(np.arange(m), (len(rows), 1)))
            assert not np.ptp(g[rows], axis=1).any()
            coverage[f"{ap.HOME[home]}_{m}"] = [len(rows), len(history)]
            if m >= 3:
                ok = age[rows].max(1) < 5
                eligible += int(ok.sum())
                equal_count = (np.sort(age[rows[ok]], axis=1)[:, None, :] == history).all(2).any(1)
                matched += int(equal_count.sum())
                # Shuffle separately inside each position across comparable complete orders.
                power = 6 ** np.arange(m)
                code = history @ power
                members = age[rows[ok]]
                equal(np.isin(np.sort(members, axis=1) @ power, code), equal_count)
                draws = rng.permuted(np.broadcast_to(members, (len(shuffled), *members.shape)), axis=1)
                shuffled += np.isin(np.sort(draws, axis=-1) @ power, code).sum(1)
            f = fold[rows[:, 0]]
            for k in np.unique(f):
                t, q = rows[f != k], rows[f == k]
                assert not np.intersect1d(g[t], g[q]).size
                bank = t.ravel() if len(t) else np.flatnonzero((h == home) & (fold != k))
                base = normalize(np.bincount(age[bank], minlength=6)[:5] + 1.0)
                p[:, q.ravel()] = estimates(age[t], age[q], history, base, k == f.min())
    multi = (h >= 0) & (size > 1)
    equal(multi, np.isfinite(p).all((0, 2)))
    assert (p[:, multi] > 0).all()
    np.testing.assert_allclose(p[:, multi].sum(2), 1, atol=1e-12, rtol=0)
    valid = multi & (age < 5)
    dev = np.arange(len(ids)) < n
    masks = dict(
        all=valid, train=valid & dev, test=valid & ~dev, large=valid & (size > 2), pair=valid & (size == 2)
    )
    masks.update({name: valid & (h == j) for j, name in enumerate(ap.HOME)})
    summary = {k: score(mask, p, age) for k, mask in masks.items()}
    ci = intervals(valid, p, g, age)
    passed = (
        all(summary[key]["log_gain"][1] > 0 for key in ("all", "train", "test")) and np.min(ci[:, 0, 0]) > 0
    )
    result = dict(
        protocol=PROTOCOL,
        seed=SEED,
        source=fare_source.DIGEST,
        methods=NAMES,
        orders=coverage,
        age_profiles=[matched, eligible],
        shuffle=dict(
            seed=SEED + 2, draws=len(shuffled), mean=float(shuffled.mean()), maximum=int(shuffled.max())
        ),
        summary=summary,
        ci_correct=ci[0].tolist(),
        ci_log_gain=ci[1].tolist(),
        advance=bool(passed),
        limits="Aggregate age-band counts only. No outcomes. Recorded ages evaluated by whole booking.",
    )
    if passed:
        CACHE.parent.mkdir(exist_ok=True)
        np.savez_compressed(CACHE, ids=ids, group=g, p=p)
        result["sha256"] = ss.gp.sha256(CACHE)
    print(summary, ci, matched, eligible, passed, flush=True)
    (jf.REPORT / "ticket_ages.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
