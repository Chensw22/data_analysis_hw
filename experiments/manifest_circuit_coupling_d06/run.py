"""Fit a class-dependent association between two latent views at fixed marginals."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.basket_prevalence_shift_d06.run import split
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, fit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.manifest_circuit_d06.model import Circuit, encode, normalized
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

ART = ROOT / "artifacts/manifest_circuit_coupling_d06"
REPORT = ROOT / "reports" / ART.name


def paired(left, right):
    return (left[:, :, :, None] * right[:, :, None, :]).reshape(2, len(left[0]), 9)


def multipliers(beta, features):
    return 1 + np.einsum("anb,ab->an", features, beta.reshape(2, 9))


def objective(beta, features, offset, y, weight):
    ratios = multipliers(beta, features)
    # A convex combination of feasible cell ratios is always positive.
    if ratios.min() <= 0:
        return np.inf, np.zeros_like(beta)
    eta = offset + np.log(ratios[1]) - np.log(ratios[0])
    loss = weight @ (np.logaddexp(0, eta) - y * eta) + np.dot(beta, beta)
    residual = weight * (expit(eta) - y)
    gradient = np.stack([sign * features[j].T @ (residual / ratios[j]) for j, sign in enumerate((-1, 1))])
    return loss, gradient.ravel() + 2 * beta


def geometry(weights):
    cells = []
    for u, v in weights:
        left, right = np.eye(4)[:, :3] - u[:3], np.eye(4)[:, :3] - v[:3]
        cells.append(np.einsum("ia,jb->ijab", left, right).reshape(16, 9))
    return cells


def estimate(features, offset, y, groups, weights):
    _, inv, count = np.unique(groups, return_inverse=True, return_counts=True)
    w = 1 / count[inv]
    w *= 2048 / w.sum()
    cells = geometry(weights)
    constraint = LinearConstraint(block_diag(*cells), -.8, 4.)
    result = minimize(objective, np.zeros(18), args=(features, offset, y, w), jac=True,
                      constraints=[constraint], method="SLSQP", options={"ftol": 1e-9, "maxiter": 160})
    assert result.success, result.message
    beta = result.x.reshape(2, 9)
    for i, (u, v) in enumerate(weights):
        ratio = 1 + (cells[i] @ beta[i]).reshape(4, 4)
        assert ratio.min() >= .2 - 1e-8 and ratio.max() <= 5 + 1e-8
        joint = np.outer(u, v) * ratio
        np.testing.assert_allclose(joint.sum(1), u, atol=1e-12, rtol=0)
        np.testing.assert_allclose(joint.sum(0), v, atol=1e-12, rtol=0)
    return beta


def verify():
    rng = np.random.default_rng(16)
    features = rng.normal(0, .1, size=(2, 50, 9))
    offset, y, w = rng.normal(size=50), rng.integers(0, 2, size=50), rng.random(50)
    beta = rng.normal(0, .12, size=18)
    fun = lambda b: objective(b, features, offset, y, w)
    numeric = [(fun(beta + e)[0] - fun(beta - e)[0]) / (2e-5) for e in np.eye(18) * 1e-5]
    np.testing.assert_allclose(fun(beta)[1], numeric, atol=1e-7, rtol=0)


def role(d, c, q, data):
    raw, y, g, _, _, tree, region, paid = data
    assert not np.isin(g[d], g[c]).any() and not np.isin(g[np.r_[d, c]], g[q]).any()
    ask = np.r_[c, q]
    teacher = fit(tree, y, d).predict_proba(tree.iloc[ask])[:, 1]
    offset = logit(teacher)
    fields, cards = encode(raw, d)
    left, right, weights = [], [], []
    for target in (0, 1):
        train = d[y[d] == target]
        model = Circuit(cards, 17382 + target)
        model.fit([x[train] for x in fields])
        up, _ = model.forward([x[ask] for x in fields])
        u, v = (model.prior @ model.edge[k] for k in (4, 5))
        left.append(normalized(up[4] * u)[:, :3] - u[:3])
        right.append(normalized(up[5] * v)[:, :3] - v[:3])
        weights.append((u, v))
    left, right = np.array(left), np.array(right)
    true = paired(left, right)
    strata = region[c] * 10 + 5 * paid[c] + np.minimum(4, (5 * teacher[:len(c)]).astype(int))
    order = np.arange(len(c))
    rng = np.random.default_rng(77721)
    for k in np.unique(strata):
        ix = np.flatnonzero(strata == k)
        order[ix] = rng.permutation(ix)
    assert np.any(order != np.arange(len(c)))
    sham = paired(left[:, :len(c)], right[:, order])
    effects, params = [], []
    for features in (true[:, :len(c)], sham):
        beta = estimate(features, offset[:len(c)], y[c], g[c], weights)
        scale = multipliers(beta, true[:, len(c):])
        effects.append(np.log(scale[1]) - np.log(scale[0]))
        params.append(beta)
    return teacher[len(c):], effects, params, weights


def forecast(tag, data):
    raw, y, g, ids, center, *_ = data
    t, q = get_rows(tag)
    a, b = split(t, g, 31513)
    path = ART / (tag + ".npz")
    protocol = sha256(REPORT / "protocol.json")
    if not path.exists():
        p, effects, coef, weights = map(np.array, zip(role(a, b, q, data), role(b, a, q, data), strict=True))
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, a=a, b=b, q=q, ids=ids[q], labels=y[t], p=p, effect=effects, coef=coef, weights=weights, protocol=protocol)
        temp.replace(path)
    with np.load(path) as z:
        for k, value in (("a", a), ("b", b), ("q", q), ("ids", ids[q]), ("labels", y[t]), ("protocol", protocol)):
            np.testing.assert_array_equal(z[k], value)
        p, effects = z["p"], z["effect"]
    base = references(tag, ids, y, center)["four_model"] if tag.startswith("alt") else center[q]
    delta = effects.mean(0)
    moved = replay(base, .5, expit(delta), .5, 1e-7)
    native = expit(logit(p)[:, None, :] + effects).mean(0)
    return q, base, moved, p.mean(0), native, delta, sha256(path)


def assess(prefix, data, scope, late):
    y = data[1]
    files, batches = {}, []
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, moved, tree, native, _, files[tag] = forecast(tag, data)
        batches.append((q, base, moved, tree, native))
        print(tag, [comparison(y[q], base, p)["net"] for p in moved], flush=True)
    q, base, moved, tree, native = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    report = {"files": files}
    for name, mask in (("overall", np.ones(len(q), bool)), ("later", late[q])):
        report[name] = {arm: dict(native=comparison(y[q[mask]], tree[mask], native[j, mask]),
                                  transfer=comparison(y[q[mask]], base[mask], moved[j, mask]))
                        for j, arm in enumerate(("true", "shuffled"))}
    return report


def main():
    verify()
    raw, y, g, ids = load_manifest()
    order, labels, members, known, late = load_members()
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(labels, y)
    tree = raw.copy()
    for c in CATEGORIES:
        tree[c] = tree[c].fillna("?").astype(str)
    _, region = np.unique(tree.HomePlanet, return_inverse=True)
    paid = (raw[FEES].to_numpy() > 0).any(1)
    data = (raw, y, g, ids, members.mean(0), tree, region, paid)
    r = {"protocol": sha256(REPORT / "protocol.json")}
    for prefix, scope in (("fold", known), ("alt", np.ones_like(known))):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    h, v = (r[k]["overall"]["true"]["transfer"]["net"] for k in ("fold", "alt"))
    r["eligible"] = (min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["true"]["transfer"]["net"] >= 0
                     and h > r["fold"]["overall"]["shuffled"]["transfer"]["net"])
    if r["eligible"]:
        q, base, moved, _, _, delta, r["full"] = forecast("full", data)
        freeze(ids[q], base, np.full(len(q), .5), expit(delta[0]), moved[0], r, version="rank_first_latent_bill_coupling", weight=.5)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
