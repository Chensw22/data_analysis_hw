"""Average all 120 class-conditional factorizations of a five-service bill."""

from pathlib import Path
import itertools
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import get_rows, teacher, odds, roster
from experiments.receipt_cross_partials_d05.run import partition
from experiments.replicated_exclusion_d05.run import states
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "service_chain_likelihood_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("all_orders",)
D = 5
B = 6


def discretize(v, bank):
    code = np.zeros(v.shape, dtype=int)
    cut = []
    for j, a in enumerate(v.T):
        x = a[bank]
        edges = np.quantile(x[x > 0], [0.25, 0.50, 0.75])
        code[:, j] = np.where(
            np.isnan(a), 0, np.where(a == 0, 1, 2 + np.searchsorted(edges, a, side="right"))
        )
        cut.append(edges)
    return code, np.array(cut)


def displace(x, state, labels, seed):
    rng = np.random.default_rng(seed)
    result = x.copy()
    for h in np.unique(2 * state + labels):
        take = np.flatnonzero(2 * state + labels == h)
        for j in range(D):
            result[take, j] = rng.permutation(x[take, j])
            np.testing.assert_array_equal(
                np.bincount(result[take, j], minlength=B), np.bincount(x[take, j], minlength=B)
            )
    return result


def density(train, st, query, sq, nstates, verify=False):
    # Each chain has normalized categorical conditionals, including for unseen cells.
    def counts(key, levels, outcome):
        return np.bincount(key * B + outcome, minlength=levels * B).reshape(levels, B)

    def probability(table, key, value, prior, strength):
        return (table[key, value] + strength * prior) / (table.sum(axis=1)[key] + strength)

    d = train.shape[1]
    powers = 1 << np.arange(d)
    cond = {}
    for j in range(d):
        a, b = train[:, j], query[:, j]
        global_p = (np.bincount(a, minlength=B) + 0.5) / (len(a) + B * 0.5)
        sm = counts(st, nstates, a)
        marg = probability(sm, sq, b, global_p[b], 8)
        for mask in range(1 << d):
            if mask & int(powers[j]):
                continue
            if not mask:
                cond[mask, j] = marg
                continue
            cols = np.flatnonzero(mask & powers)
            base = B ** len(cols)
            scale = B ** np.arange(len(cols))
            tridx = train[:, cols] @ scale
            qidx = query[:, cols] @ scale
            pooled = probability(counts(tridx, base, a), qidx, b, global_p[b], 8)
            local = counts(st * base + tridx, nstates * base, a)
            cond[mask, j] = probability(local, sq * base + qidx, b, 0.5 * (pooled + marg), 12)
    dp = [np.ones(len(query))]
    for mask in range(1, 1 << d):
        choices = np.flatnonzero(mask & powers)
        dp.append(
            sum(dp[mask ^ (1 << int(j))] * cond[mask ^ (1 << int(j)), j] for j in choices) / len(choices)
        )
    if verify:
        direct = np.zeros(min(15, len(query)))
        for order in itertools.permutations(range(d)):
            mask = 0
            val = np.ones(len(direct))
            for j in order:
                val *= cond[mask, j][: len(direct)]
                mask |= 1 << j
            direct += val / math.factorial(d)
        np.testing.assert_allclose(dp[-1][: len(direct)], direct, rtol=1e-12, atol=1e-15)
    joint = np.log(dp[-1])
    independent = sum(np.log(cond[0, j]) for j in range(d))
    return independent, joint


def fit(x, offset, y):
    # Fixed weak ridge on the intercept and evidence coefficients in sum-log-loss units.
    def obj(b):
        u = offset + x @ b
        return np.sum(np.logaddexp(0, u) - y * u) + 4 * b @ b, x.T @ (expit(u) - y) + 8 * b

    out = minimize(
        obj, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"ftol": 1e-13, "gtol": 1e-7}
    )
    assert out.success, out.message
    return out.x


def estimate(v, state, y, prior, bank, cal, q, seed):
    code, cuts = discretize(v, bank)
    a, b = code[bank], code[np.r_[cal, q]]
    s, t = state[bank], state[np.r_[cal, q]]
    n = int(state.max()) + 1
    fake = displace(a, s, y[bank], seed)
    p = []
    effects = []
    conditional = []
    for table in (a, fake):
        ll = []
        for c in (0, 1):
            sel = y[bank] == c
            ll.append(density(table[sel], s[sel], b, t, n, verify=True))
        conditional.append(np.asarray(ll)[:, :, len(cal) :])
        independent, joint = np.asarray(ll[1]) - ll[0]
        effects.append([independent, joint - independent])
    np.testing.assert_array_equal(effects[0][0], effects[1][0])
    base = np.c_[np.ones(len(b)), effects[0][0]]
    for x in (base, np.c_[base, effects[0][1]], np.c_[base, effects[1][1]]):
        coef = fit(x[: len(cal)], prior[cal], y[cal])
        p.append(expit(prior[q] + x[len(cal) :] @ coef))
    counts = np.bincount(s, minlength=n)
    successes = np.bincount(s, weights=y[bank], minlength=n)
    prior_state = odds((successes + 8 * (y[bank].sum() + 0.5) / (len(bank) + 1)) / (counts + 8))[state[q]]
    native = np.stack([expit(prior_state + law[1] - law[0]) for law in conditional])
    return p, cuts, native, conditional


def run(tag, ids, y, v, state):
    t, q = get_rows(tag)
    raw, src = teacher(tag, ids, t, q)
    a, b = partition(ids, t, np.ones(len(ids), bool))
    prior = np.full(len(ids), np.nan)
    prior[np.r_[t, q]] = odds(raw)
    fits = [
        estimate(v, state, y, prior, bank, cal, q, seed) for bank, cal, seed in ((a, b, 88153), (b, a, 88159))
    ]
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        a=a,
        b=b,
        source=src,
        teacher=raw,
        protocol=sha256(REPORT / "protocol.json"),
        p=[a[0] for a in fits],
        cuts=[a[1] for a in fits],
        native=[a[2] for a in fits],
        conditional_log_density=[a[3] for a in fits],
    )
    tmp.replace(OUT / f"{tag}.npz")
    print(tag, len(q), flush=True)


def read(tag, ids, y, t, q):
    a, b = partition(ids, t, np.ones(len(ids), bool))
    raw, src = teacher(tag, ids, t, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("a", a),
            ("b", b),
            ("source", src),
            ("teacher", raw),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        p = z["p"]
    assert p.shape == (2, 3, len(q)) and np.isfinite(p).all()
    predicted = expit(odds(p).mean(0))
    return predicted[:1], predicted[None, 1:]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    v = roster(ids)[0]
    state = np.unique(states(ids), return_inverse=True)[1]
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                ev = assess(OUT, REPORT, read, METHODS, "rank_first_service_chain_likelihood")
                if not ev["repeat"] or ("repartitioned" in ev and not ev["eligible"]):
                    break
            elif not (OUT / f"{tag}.npz").exists():
                run(tag, ids, y, v, state)
            else:
                read(tag, ids, y, *get_rows(tag))
