"""Fit a latent shift process jointly with fare-state and transport coefficients."""

import json
import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import state_sequence as sq
from experiments.local_d14.state_sequence import up, ps, REPORT, NODES, PRIOR

ARMS = ("joint", "independent", "position")


def design(x, g):
    rows, raw = ps.design(x, g)
    a = list(sq.state_position.designs(x, rows, raw))[1]
    arrays = sq.expand(a, sq.contrasts(x, g, rows)[0])
    loc = x.iloc[rows]
    u = (loc.CabinNumber.fillna(0).to_numpy() - 165) / 60
    mask = (loc.Deck + loc.Side).eq("CS").fillna(False).to_numpy(bool)
    z = mask * np.exp(-0.5 * u * u)
    basis = np.c_[2 * z, u * z, (u * u - 1) * z]
    X, Z, U, Q = arrays
    k, seq = sq.tables(x, g, rows)
    order, gap = seq[0]
    missing = np.setdiff1d(np.arange(len(rows)), k)
    sequence = (np.r_[k[order], missing], np.r_[gap, np.full(len(missing), np.inf)])
    return rows, arrays, (np.c_[X, basis], Z, U, Q), sequence


def compress(seq, t):
    # Integrate out silent positions. Products of adjacent persistences preserve the kernel.
    order, gap = seq
    keep = np.isin(order, t)
    h = np.flatnonzero(keep)
    assert h.size == len(t)
    widths = np.r_[np.inf, np.add.reduceat(np.r_[gap[1:], 0.0], h)[:-1]]
    return order[h], widths


@njit
def messages(emit, stick, prior):
    n, k = emit.shape
    left = np.empty_like(emit)
    prev = prior.copy()
    score = 0.0
    for i in range(n):
        scale = 0.0
        for j in range(k):
            left[i, j] = stick[i] * prev[j] + (1 - stick[i]) * prior[j]
            prev[j] = left[i, j] * emit[i, j]
            scale += prev[j]
        score += np.log(scale)
        for j in range(k):
            prev[j] /= scale
    prev = prior.copy()
    for i in range(n - 1, -1, -1):
        s = 0.0 if i == n - 1 else stick[i + 1]
        scale = weight = 0.0
        for j in range(k):
            now = s * prev[j] + (1 - s) * prior[j]
            left[i, j] *= now / prior[j]
            weight += left[i, j] * emit[i, j]
            prev[j] = now * emit[i, j]
            scale += prev[j]
        for j in range(k):
            prev[j] /= scale
            left[i, j] /= weight
    return score, left


@njit
def derivatives(a, b, gate, stick, prior, sign):
    emit = np.empty_like(gate)
    for i in range(len(a)):
        for j in range(len(prior)):
            w = gate[i, j]
            emit[i, j] = (1 - w) * a[i] + w * b[i]
    ds = np.zeros(len(a))
    dg = np.zeros(len(a))
    gap = ll = 0.0
    for s in stick:
        val, m = messages(emit, s, prior)
        ll += val
        for i in range(len(a)):
            lo = hi = grad = 0.0
            for j in range(len(prior)):
                w = gate[i, j]
                lo += m[i, j] * (1 - w)
                hi += m[i, j] * w
                grad += m[i, j] * w * (1 - w)
            below = a[i] * (1 - a[i]) * lo
            above = b[i] * (1 - b[i]) * hi
            ds[i] += below + above
            dg[i] += grad * (b[i] - a[i])
            gap += above * sign[i]
    return ll, ds, dg, gap


def objective(beta, X, Z, offset, sign, stick):
    d = X.shape[1]
    score = X @ beta[:d]
    gate = offset + Z @ beta[d:-1]
    w = expit(gate[:, None] + 3 * NODES)
    a = expit(sign * score)
    b = expit(sign * (score + 3 * beta[-1]))
    ll, ds, dg, db = derivatives(a, b, w, stick, PRIOR, sign)
    grad = np.r_[X.T @ (sign * ds), Z.T @ dg, 3 * db]
    return 0.5 * beta @ beta - ll / len(stick), beta - grad / len(stick)


def fitdata(arrays, seq, t, labels):
    r, space = compress(seq, t)
    loc = np.searchsorted(t, r)
    np.testing.assert_array_equal(t[loc], r)
    X, Z, U, Q = arrays
    return X[r], Z[r], U[r] + Q[r], 2.0 * labels[loc] - 1, np.exp(-space[None, :] / np.array([[5.0], [50.0]]))


def fit(init, args):
    opt = minimize(
        objective,
        init,
        args=args,
        jac=True,
        method="L-BFGS-B",
        bounds=[(None, None)] * (len(init) - 1) + [(0, None)],
        options=dict(ftol=1e-10, maxiter=1500, maxcor=25),
    )
    assert opt.success, opt.message
    return opt.x


def forecast(beta, arrays, seq, t, q, labels, components=False):
    X, Z, U, Q = arrays
    score = X @ beta[: X.shape[1]]
    gate = U + Q + Z @ beta[X.shape[1] : -1]
    w = expit(gate[:, None] + 3 * NODES)
    a = expit(score)
    b = expit(score + 3 * beta[-1])
    pred = (1 - w) * a[:, None] + w * b[:, None]
    likelihood = np.ones_like(pred)
    likelihood[t] = np.where(labels[:, None], pred[t], 1 - pred[t])
    assert (likelihood[q] == 1).all()
    if components:
        post = np.mean([sq.posterior(seq, likelihood, w, r)[q] for r in (5.0, 50.0)], axis=0)
        return np.stack([a[q], b[q], post])
    return np.mean([sq.posterior(seq, likelihood, pred, r)[q] for r in (5.0, 50.0)], axis=0)


def trial(old, new, seq, t, q, labels):
    table = np.arange(len(old[0])), (seq,)

    def separate(arr):
        return sq.predict(table, arr, t, q, labels, "conditional")[1]

    args = fitdata(new, seq, t, labels)
    init = ps.coefficients(new, t, labels, "conditional")[0]
    joint = fit(init, args)
    ind = fit(init, (*args[:-1], np.zeros_like(args[-1][:1])))
    pred = [forecast(b, new, seq, t, q, labels) for b in (joint, ind)]
    return np.stack([separate(old), *pred, separate(new)]), np.array([joint[-1], ind[-1]]) * 3


def run():
    x, y, g, ids, base = sq.age_transfer.inputs()
    rows, old, new, seq = design(x, g)
    i = rows[rows < len(y)]
    ref = json.loads((REPORT / "state_decks.json").read_text())
    native, parts, totals, gaps, matched = [], [], [], [], []
    for key, p in zip(up.PANELS, base, strict=True):
        f = ps.late_transfer.inputs(key, ids, g, len(y))[0][i]
        out = np.full((1 + len(ARMS), len(i)), np.nan)
        for fold in np.unique(f):
            t, q = np.where(f != fold)[0], np.where(f == fold)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            out[:, q], gap = trial(old, new, seq, t, q, y[i[t]])
            gaps.append(gap.round(4).tolist())
        assert np.isfinite(out).all()
        correct = ((out >= 0.5) == y[i]).sum(1)
        assert correct[0] == ref["correct"][ref["panels"].index(key)][1]
        totals.append(correct.tolist())
        native.append((out[0], out[1:]))
        matched.append((out[2], out[[1]]))
        pred = np.tile(p, (len(ARMS), 1))
        pred[:, i] = 0.75 * p[i] + 0.25 * out[1:]
        parts.append((p, pred))
        print(key, correct, flush=True)
    stand, _ = ps.sleep_propensity.assess(y[i], g[i], native, ARMS)
    check, _ = ps.sleep_propensity.assess(y[i], g[i], matched, ("joint",))
    full, ok = ps.sleep_propensity.assess(y, g, parts, ARMS)
    d = dict(
        protocol="20623076",
        panels=up.PANELS,
        order=["mean", "lower", "upper"],
        correct_order=["state_decks", *ARMS],
        correct=totals,
        native=stand,
        vs_independent=check,
        gaps_joint_independent=gaps,
        full=full,
        advance=bool(ok and all(stand["joint"][metric][0] > 0 for metric in ("net", "log_gain"))),
        limits="Selected geometry after inspecting development outcomes. Splits reuse the same labels.",
    )
    (REPORT / "joint_sequence.json").write_text(json.dumps(d, indent=2) + "\n")


GATES = ("both", "unrestricted", "up", "down", "override")


def select(p, score):
    from scipy.special import logit

    eligible = (score >= 0.8) | (score <= 0.2)
    flip = (p >= 0.5) != (score >= 0.5)
    avg = expit(0.5 * (logit(p) + logit(np.clip(score, 1e-10, 1 - 1e-10))))
    return np.array(
        [
            np.where(flip & eligible, avg, p),
            np.where(flip, avg, p),
            np.where(flip & (score >= 0.8), avg, p),
            np.where(flip & (score <= 0.2), avg, p),
            np.where(flip & eligible, score, p),
        ]
    )


def impose(p, base, out):
    use = ((base >= 0.5) == (p >= 0.5)) & ((out >= 0.5) != (p >= 0.5))
    return np.where(use, out, base)


def overlap(y, parts):
    sel = np.array([(p >= 0.5) != (out[0] >= 0.5) for p, out in parts])
    hit = np.array([(out[0] >= 0.5) == y for p, out in parts]) & sel
    count = sel.sum(0)
    ans = {}
    for low in (1, 3, 6):
        chosen = count >= low
        ans[str(low)] = dict(
            rows=int(chosen.sum()),
            fixed_each_time=int((chosen & (hit.sum(0) == count)).sum()),
            harmed_each_time=int((chosen & (hit.sum(0) == 0)).sum()),
        )
    return ans


CONTRASTS = ("both", "retail", "personal", "half", "exchanged", "flattened")


def tilt(p, fields, retail):
    from scipy.special import logit

    a, b, w = fields
    center = np.where(retail, 0.3, 0.7)

    def odds(z):
        return logit(np.clip(z, 1e-12, 1 - 1e-12))

    def adjust(c, slope):
        v = expit(slope * odds(w) + (1 - slope) * odds(c))
        return expit(logit(p) + odds(a + (b - a) * v) - odds(a + (b - a) * w))

    main = adjust(center, 1.5)
    return np.stack(
        [
            main,
            np.where(retail, main, p),
            np.where(retail, p, main),
            adjust(0.5, 1.5),
            adjust(1 - center, 1.5),
            adjust(center, 0.5),
        ]
    )


def agreement(p, proposed, base):
    from scipy.special import logit

    moved = expit(logit(base) + (logit(proposed) - logit(p)))
    keep = (
        ((p >= 0.5) == (base >= 0.5))
        & ((proposed >= 0.5) == (moved >= 0.5))
        & ((moved >= 0.5) != (base >= 0.5))
    )
    return np.where(keep, moved, base), moved


def direct_report(parts, arms, names, official, g, y, support):
    import pandas as pd

    current = json.loads((REPORT / "sequence_contrast.json").read_text())
    local, _ = ps.sleep_propensity.assess(y, g, parts, CONTRASTS)
    assert local == current["local"]
    metrics = {}
    ok = True
    for name, scores in arms.items():
        both, raw = [], []
        for (p, v), base in zip(parts, scores, strict=True):
            combined, shifted = agreement(p, v, base)
            both.append((base, combined))
            raw.append((base, shifted))
        a, passed = ps.sleep_propensity.assess(y, g, both, CONTRASTS)
        b, _ = ps.sleep_propensity.assess(y, g, raw, CONTRASTS)
        metrics[name] = dict(consistent=a, direct=b, selected=overlap(y, both))
        if name == "proxy":
            ok = ok and passed
        else:
            ok = ok and min(a["both"][m][0] for m in ("net", "log_gain")) > 0
    p0, offer, best = official
    out, u = agreement(p0, offer, best)
    chosen = (out >= 0.5) != (best >= 0.5)
    assert np.all(~chosen | ((offer >= 0.5) != (p0 >= 0.5)))
    k = chosen[0]
    path = up.CACHE / "sequence_agreement.csv"
    frame = pd.DataFrame(dict(PassengerId=names, Transported=out[0] >= 0.5))
    assert len(frame) == 4277 and frame.PassengerId.is_unique
    frame.to_csv(path, index=False)
    pd.testing.assert_frame_equal(pd.read_csv(path), frame)
    info = dict(
        changed=chosen.sum(1).tolist(),
        unrestricted=((u >= 0.5) != (best >= 0.5)).sum(1).tolist(),
        ids=names[k].tolist(),
        support=np.sum(support, axis=0)[k].tolist(),
        fits=len(support),
        local_only=path.name,
        sha256=up.ar.sha256(path),
        before=best[k].round(6).tolist(),
        after=out[0, k].round(6).tolist(),
    )
    print(info)
    d = dict(
        protocol="ede6d6e9",
        panels=up.PANELS,
        arms=CONTRASTS,
        order=["mean", "lower", "upper"],
        metrics=metrics,
        test=info,
        advance=bool(ok and k.any()),
        limits="Diagnostic after observing transfer from upward_prices. Proxy uses ranked. Only the test comparison uses actual scored probabilities.",
    )
    (REPORT / "sequence_agreement.json").write_text(json.dumps(d, indent=2) + "\n")


def confidence(contrast=False, direct=False):
    from experiments.local_d14.roster_contrasts import FEES

    gates = CONTRASTS if contrast else GATES
    x, y, g, ids, base = sq.age_transfer.inputs()
    n = len(y)
    rows, _, arrays, seq = design(x, g)
    i = rows[rows < n]
    test = np.flatnonzero(rows >= n)
    assert not np.intersect1d(g[:n], g[n:]).size
    ref = json.loads((REPORT / "joint_sequence.json").read_text())
    fees = x[FEES].to_numpy(float)[rows]
    retail = fees[:, 1:3].sum(1) >= fees[:, [0, 3, 4]].sum(1)

    def predictions(t, q):
        labels = y[i[t]]
        init = ps.coefficients(arrays, t, labels, "conditional")[0]
        beta = fit(init, fitdata(arrays, seq, t, labels))
        return forecast(beta, arrays, seq, t, q, labels, components=True)

    def apply(p, fields, r):
        a, b, w = fields
        raw = a + (b - a) * w
        if contrast:
            return raw, tilt(p, fields, retail[r])
        return raw, select(p, raw)

    with np.load(up.CACHE / "upward_prices.npz") as z:
        p0 = z["aligned"][n:]
        for key in up.PANELS:
            up.equal(z[key][n:], p0)
    names, best = up.late_stable.scored()
    up.equal(names, ids[n:])
    score = p0.copy()
    offer = np.tile(p0, (len(gates), 1))
    dst = rows[test] - n
    score[dst], offer[:, dst] = apply(p0[dst], predictions(np.arange(len(i)), test), test)
    merged = impose(p0, best, offer)
    selected = (merged >= 0.5) != (best >= 0.5)
    k = np.flatnonzero(selected[0])
    picks = np.searchsorted(rows, k + n)
    up.equal(rows[picks], k + n)
    support = []
    parts, matched = [], []
    others = {key: [] for key in ("proxy", "global_pair", "regional", "paid", "food_density")}
    for index, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        fold, inputs = up.source(key, x, y, g, ids)
        if direct:
            guardian, _, raw, paid, food = inputs
            for dest, v0 in zip(others.values(), (guardian, raw[0], raw[1], paid, food), strict=True):
                dest.append(v0)
        f = fold[i]
        v = p.copy()
        proposal = np.tile(p, (len(gates), 1))
        for h in np.unique(f):
            t, q = np.where(f != h)[0], np.where(f == h)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            fields = predictions(t, np.r_[q, picks])
            v[i[q]], proposal[:, i[q]] = apply(p[i[q]], fields[:, : len(q)], q)
            u, change = apply(p0[k], fields[:, len(q) :], picks)
            if direct:
                accepted = np.zeros_like(selected[0])
                adjusted = agreement(p0[k], change[0], best[k])[0]
                accepted[k] = (adjusted >= 0.5) != (best[k] >= 0.5)
                support.append(accepted)
            elif contrast:
                support.append((change[0] >= 0.5) == (offer[0, k] >= 0.5))
            else:
                support.append(np.where(score[k] >= 0.8, u >= 0.8, u <= 0.2))
        assert int(((v[i] >= 0.5) == y[i]).sum()) == ref["correct"][index][1]
        parts.append((p, proposal))
        matched.append((inputs[0], impose(p, inputs[0], proposal)))
    if direct:
        return direct_report(parts, others, names, (p0, offer, best), g, y, support)
    local, ok = ps.sleep_propensity.assess(y, g, parts, gates)
    proxy, _ = ps.sleep_propensity.assess(y, g, matched, gates)
    info = dict(
        changed_local=((offer >= 0.5) != (p0 >= 0.5)).sum(1).tolist(),
        changed_best=selected.sum(1).tolist(),
        up=int((offer[0, k] >= 0.5).sum()),
        down=int((offer[0, k] < 0.5).sum()),
        support=np.sum(support, axis=0).tolist(),
        ids=names[k].tolist(),
    )
    print(info)
    d = dict(
        protocol="9fb96a30" if contrast else "44bc5f02",
        panels=up.PANELS,
        arms=gates,
        order=["mean", "lower", "upper"],
        local=local,
        proxy=proxy,
        overlap=overlap(y, parts),
        proxy_overlap=overlap(y, matched),
        test=info,
        advance=bool(ok and all(proxy["both"][m][0] > 0 for m in ("net", "log_gain"))),
        limits="Threshold informed by prior inspection. The historical-rule proxy starts from ranked. Only test uses the actual scored predictions.",
    )
    filename = "sequence_contrast.json" if contrast else "sequence_confidence.json"
    (REPORT / filename).write_text(json.dumps(d, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    with threadpool_limits(1):
        if "--agreement" in sys.argv:
            confidence(contrast=True, direct=True)
        elif "--contrast" in sys.argv:
            confidence(contrast=True)
        elif "--confidence" in sys.argv:
            confidence()
        else:
            run()
