"""Update the two possible reference fares of a donor using training outcomes only."""

import json
import numpy as np
from scipy.special import expit, ndtr, log_ndtr
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_prices as ap
from experiments.local_d15 import track_probit as tp
from experiments.local_d15.track_probit import lin, cv, ct, sc

PROTOCOL = "ceb337fa"
NAMES = ("aligned", "same_deck", "original", "original_same", "train_only", "half", "reverse")


def kernels(x, g, pay):
    assert "Transported" not in x and "Name" not in x
    index = np.full(len(g), -1, int)
    index[pay] = np.arange(len(pay))
    sizes = np.zeros((2, 2, 3), int)
    arrays = [[[] for _ in range(3)] for _ in range(2)]
    deck = x.Deck.to_numpy()[pay]
    used = []
    for h, i, L, w, a, r, _ in ap.inputs(x, g):
        if h >= 2:
            continue
        active = index[i] >= 0
        u = index[i[active]]
        used.extend(u)
        for j, m in enumerate((L - ap.AGE[h, a] - ap.ROUTE[h, r], L)):
            for k, d in enumerate((-ap.PEAK[h], 0, ap.PEAK[h])):
                left, right, value = ap.neighbors(g[pay[u]], m[active], w[active], d)
                src, dst = u[left], u[right]
                assert np.all(g[pay[src]] != g[pay[dst]])
                arrays[j][k].append((src, dst, value))
                sizes[h, j, k] = len(src)
    cv.equal(np.sort(used), np.arange(len(pay)))
    storage = []
    for layout in arrays:
        all_fees, same = [], []
        for edges in layout:
            a, b, v = map(np.concatenate, zip(*edges, strict=True))
            bank = csr_matrix((v, (a, b)), shape=(len(pay), len(pay)))
            agree = deck[a] == deck[b]
            all_fees.append(bank)
            same.append(csr_matrix((v[agree], (a[agree], b[agree])), shape=bank.shape))
        for bank in (all_fees, same):
            assert (bank[0] - bank[2].T).count_nonzero() == 0
            storage.append(bank)
    print("edge counts", sizes, flush=True)
    return storage, sizes


def ratio(bank, p, mask, q):
    left, center, right = bank
    high = 0.25 + left[q] @ ((1 - p) * mask) + center[q] @ (p * mask)
    low = 0.25 + center[q] @ ((1 - p) * mask) + right[q] @ (p * mask)
    return np.log(high) - np.log(low)


def update(bank, before, after, known, q):
    active = np.ones_like(before)

    def difference(arrays, support):
        return ratio(arrays, after, support, q) - ratio(arrays, before, support, q)

    full = [difference(m, active) for m in bank]
    return np.stack([*full, difference(bank[0], known), 0.5 * full[0], -full[0]])


def compare(theta, material, t, labels, q):
    X, Z, V, bank = material
    d = X.shape[1]
    lo = X @ theta[:d]
    hi = lo + 3 * theta[-1]
    field = V + Z @ theta[d:-1]
    before = expit(field)
    known = np.zeros(len(X), bool)
    known[t] = True
    assert not known[q].any()
    sign = 2.0 * labels - 1
    after = before.copy()
    after[t] = expit(field[t] + log_ndtr(sign * hi[t]) - log_ndtr(sign * lo[t]))
    cv.equal(before[~known], after[~known])
    w = update(bank, before, after, known, q)
    posterior = expit(field[q] + np.vstack([np.zeros(len(q)), w]))
    value = ndtr(lo[q]) + posterior * (ndtr(hi[q]) - ndtr(lo[q]))
    cv.equal(posterior[0], before[q])
    info = dict(
        changed_state_over_01=(abs(posterior[1:] - posterior[0]) > 0.1).sum(1).tolist(),
        matched=int((abs(w[0]) > 1e-9).sum()),
        average_shift=round(float(abs(w[0]).mean()), 6),
    )
    return value, info


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    f, final, _, hashes = sc.inputs(y, g, ids)
    X, _, R, _, Z, V = arrays
    bank, sizes = kernels(x, g, pay)
    material = (np.c_[X, R], Z, V, bank)
    parts, bills, fits = [], [], {}
    for m, ref in zip((6, 12), final[1:], strict=True):
        part, bill, fits[m] = tp.panel(args, pay, arrays, material, f % m, ref, compare, NAMES)
        parts.append(part)
        bills.append(bill)
    i = pay[pay < len(y)]
    stats, ok = ct.summarize(y, g, final, parts, np.isin(np.arange(len(y)), i), NAMES)
    native, _ = cv.up.sleep_propensity.assess(y[i], g[i], bills, NAMES)
    for k, v in native.items():
        v["nets"] = np.subtract(v["fixed"], v["harmed"]).tolist()
        print(k, v["nets"], v["by_split_log_gain"], flush=True)
    top = native[NAMES[0]]
    passed = ok and min(top["nets"] + top["by_split_log_gain"]) > 0
    report = dict(
        protocol=PROTOCOL,
        sources=hashes,
        n=len(i),
        edge_counts=sizes.tolist(),
        fits=fits,
        stats=stats,
        native=native,
        advance=bool(passed),
        limits="Only training orders supply transport likelihoods. Prices are observed for the full manifest. Both evaluations share development labels.",
    )
    (cv.REPORT / "posterior_fares.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
