"""Test whether location lowers the probability of remaining aboard by a common factor."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import binary_vote, booking3, booking3_eval, extra_transfer, late_stable, same_vote
from experiments.local_d14.roster_contrasts import CACHE, REPORT, odds
from experiments.solo_zones_d14.affinity import inputs, fit_offsets

NAMES = ("flat", "odds", "independent")
equal = np.testing.assert_array_equal


def design(x):
    number = x.CabinNumber.to_numpy(float)
    result = {}
    for deck in ("F", "G"):
        use = (x.Side.eq("S") & x.Deck.eq(deck)).to_numpy(bool, na_value=False) & np.isfinite(number)
        centers = np.arange(0, number[use].max() + 75, 75)
        result[deck] = use, np.exp(-0.5 * ((np.nan_to_num(number)[:, None] - centers) / 90.0) ** 2)
    return result


def evaluate(theta, b, Z, independent):
    location = Z @ theta[2:]
    eta = b * theta[1] + theta[0]
    if independent:
        # 1-p = (1-sigmoid(eta))*exp(-location/2)
        total = np.logaddexp(0, eta) + 0.5 * location
        p = -np.expm1(-total)
        return p, expit(eta), 0.5
    p = expit(eta + location)
    return p, p, p


def loss(theta, b, Z, target, independent):
    p, db, dz = evaluate(theta, b, Z, independent)
    p = np.clip(p, 1e-14, 1 - 1e-14)
    scale = (p - target) / p
    penalty = theta.copy()
    penalty[1] -= 1
    value = -np.where(target, np.log(p), np.log1p(-p)).sum() + 0.5 * penalty @ penalty
    score = scale * db
    gradient = np.r_[score.sum(), b @ score, Z.T @ (scale * dz)]
    return value, gradient + penalty


def fit(b, Z, target, model):
    if model == "flat":
        Z = Z[:, :0]
    independent = model == "independent"
    opt = minimize(
        loss,
        np.r_[0.0, 1.0, np.zeros(Z.shape[1])],
        args=(b, Z, target, independent),
        bounds=[(None, None)] * 2 + [(0.0, None)] * Z.shape[1],
        method="L-BFGS-B",
        jac=True,
        options=dict(ftol=1e-12, gtol=1e-7, maxiter=500),
    )
    assert opt.success, opt.message
    return opt.x


def predict(features, g, t, labels, q, geo):
    assert not np.intersect1d(g[t], g[q]).size and len(t) == len(labels)
    idx = np.r_[t, q]
    r = np.arange(len(t))
    base = fit_offsets(features[idx], g[idx], labels, r, np.arange(len(t), len(idx)))
    train, query = base[: len(t)], base[len(t) :]
    result = np.full((3, len(q)), np.nan)
    for mask, z in geo.values():
        a = mask[t]
        b = mask[q]
        for j, name in enumerate(NAMES):
            coef = fit(train[a], z[t[a]], labels[a], name)
            result[j, b] = evaluate(coef, query[b], z[q[b], : len(coef) - 2], name == "independent")[0]
    assert np.all(np.isfinite(result[:, geo["F"][0][q] | geo["G"][0][q]]))
    return result


def sources(key, x, y, g, ids):
    n = len(y)
    if key == "matched":
        for j in range(5):
            tag = f"fold{j}"
            t, q = same_vote.get_rows(tag)
            masked = np.full(len(y), -1)
            masked[t] = y[t]
            eta, raw, tab = same_vote.layers(tag, ids, masked, t, q)
            with np.load(CACHE / f"same_vote_{tag}.npz") as z:
                for k, v in dict(t=t, q=q, ids=ids[q], labels=y[t], raw=raw).items():
                    equal(z[k], v)
                tree, stages, inner = z["tree"], z["stages"], z["inner"]
            parents = {
                k: same_vote.reference(eta, v >= 0.5)
                for k, v in dict(main=tree.mean(0), tabicl=tab, combined=(tree.sum(0) + tab) / 3).items()
            }
            yield t, q, parents, stages, inner
        return
    fold, raw, s, refs = extra_transfer.source(key, x, y, g, ids)
    h = extra_transfer.refits(None, key, x, y, g, ids, fold, raw)
    _, _, base = next(binary_vote.arms(key, None, g, y, ids, fold, raw, refs))
    for j in np.unique(fold):
        q = np.flatnonzero(fold == j)
        t = np.arange(n) if key == "test" else np.flatnonzero(fold != j)
        yield t, (q + n if key == "test" else q), dict(main=base[q]), s[:, q], h[:, :, q]


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    geo = design(x)
    features = inputs(x, g)[0]
    result = dict(
        protocol="5260efef",
        panels={},
        limits="Previously inspected spatial patterns and repeated training outcomes. Historical proxies use only 8532 passengers.",
    )
    for key in ("new", "macro", "matched", "test"):
        rows = []
        fold = []
        values = []
        bank = {}
        for j, (t, q, parents, stages, inner) in enumerate(sources(key, x, y, g, ids)):
            p = predict(features, g, t, y[t], q, geo)
            used = np.isfinite(p[0])
            rows.append(q[used])
            fold.append(np.full(used.sum(), j))
            values.append(p[:, used])
            for name, parent in parents.items():
                best = extra_transfer.decisions(np.zeros(len(q), int), stages, inner, parent)[0]
                if key == "test":
                    np.testing.assert_allclose(best, late_stable.scored()[1], rtol=0, atol=1e-12)
                lock = (best >= 0.5) != (parent >= 0.5)
                delta = 0.5 * (odds(p[2, used]) - odds(p[1, used]))
                trial = np.where(lock[used], best[used], expit(odds(best[used]) + delta))
                bank.setdefault(name, []).append(np.stack((best[used], trial)))
            print(key, j, len(t), used.sum(), flush=True)
        i = np.concatenate(rows)
        f = np.concatenate(fold)
        assert len(i) == len(np.unique(i))
        flat, logistic, independent = np.column_stack(values)
        primary = {name: np.column_stack(z) for name, z in bank.items()}
        if key == "test":
            b, v = primary["main"]
            changed = (b >= 0.5) != (v >= 0.5)
            result["test"] = dict(
                eligible=len(i),
                changes=int(changed.sum()),
                up=int(np.sum(changed & (v >= 0.5))),
                by_deck={k: int(sum(m[i] & changed)) for k, (m, z) in geo.items()},
            )
            print(result["test"])
            continue
        r = result["panels"][key] = {}
        for label, m in dict(all=np.ones(len(i), bool), F=geo["F"][0][i], G=geo["G"][0][i]).items():
            info = r[label] = dict(rows=int(m.sum()))
            for k, (a, b) in dict(
                location=(flat, logistic), mechanism=(logistic, independent), **primary
            ).items():
                stats = booking3_eval.summary(y[i[m]], g[i[m]], f[m], a[m], b[m])
                info[k] = {field: stats[field] for field in ("fixed", "harmed", "net", "by_fold", "log_gain")}
                info[k]["interval"] = stats["orders"]["interval"]
            print(
                key, label, [(k, v["net"], v["log_gain"]) for k, v in info.items() if k != "rows"], flush=True
            )
    (REPORT / "cabin_exposure.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
