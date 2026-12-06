"""Estimate joint binary forecast evidence conditional on the incumbent probability."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.foundation_committee import source_probabilities
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/conditional_expert_votes_d06"
REPORT = ROOT / "reports" / OUT.name
MODES = ("independent", "factor", "shuffled")


def nodes(n):
    x, w = np.polynomial.hermite.hermgauss(n)
    return np.sqrt(2) * x, np.log(w / np.sqrt(np.pi))


def inputs():
    ids, y, members, known, late = load_members()
    names, matrix, _ = source_probabilities(ids, y, known)
    committee = ROOT / "artifacts/foundation_committee_d02.npz"
    with np.load(committee) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["matrix"], matrix)
    names = names + ["long_local_causilo", "raw_catboost"]
    votes = np.full((len(ids), len(names)), np.nan)
    votes[:, :-2] = (matrix >= 0).astype(float)
    files = [committee]
    for tag in [*(f"fold{k}" for k in range(5)), "full"]:
        t, q = get_rows(tag)
        assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
        for idx, path, sel in [
            (-2, ROOT / f"artifacts/causilo_joint_4096_d05/{tag}.npz", (0,)),
            (-1, ROOT / f"artifacts/booking_surname_origin_d05/{tag}_refit_tree.npz", (0, 0)),
        ]:
            with np.load(path) as z:
                for key, v in (("ids", ids[q]), ("q", q), ("t", t), ("labels", y[t])):
                    np.testing.assert_array_equal(z[key], v)
                p = z["p"][sel]
            assert np.isfinite(p).all() and p.shape == q.shape
            votes[q, idx] = p >= 0.5
            files.append(path)
    return (
        ids,
        y,
        members.mean(0),
        known,
        late,
        votes,
        names,
        {str(f.relative_to(ROOT)): sha256(f) for f in files},
    )


def features(p):
    margin = np.clip(logit(np.clip(p, 1e-7, 1 - 1e-7)), -6, 6) / 2
    return np.column_stack((np.ones(len(p)), np.minimum(margin, 0), np.maximum(margin, 0)))


def parts(x, votes, theta, quad, grad=False):
    baseline = x @ theta[:-1]
    u, lw = quad
    score = baseline[:, None, :] + u[None, :, None] * theta[-1]
    signed = (2 * votes[:, None, :] - 1) * score
    ll = lw[None, :] - np.logaddexp(0, -signed).sum(axis=2)
    value = logsumexp(ll, axis=1)
    if not grad:
        return value
    post = np.exp(ll - value[:, None])
    residual = (votes[:, None, :] - expit(score)) * post[:, :, None]
    g = x.T @ residual.sum(1)
    loading = (residual.sum(0) * u[:, None]).sum(0)
    return value, np.vstack((g, loading))


def marginal_fit(x, votes, factor):
    d = x.shape[1]
    m = votes.shape[1]
    penalty = np.array([0.4, 3.0, 3.0, 2.0])[:, None]
    quad = nodes(15) if factor else (np.array([0.0]), np.array([0.0]))
    init = np.zeros((d + 1, m))
    init[0] = logit((votes.sum(0) + 1) / (len(votes) + 2))
    if factor:
        init[-1] = 1.0
    bounds = [(None, None)] * (d * m) + ([(0.0, 3.0)] if factor else [(0.0, 0.0)]) * m

    def loss(vector):
        theta = vector.reshape(init.shape)
        ll, g = parts(x, votes, theta, quad, True)
        return (-ll.sum() + 0.5 * np.sum(penalty * theta**2)) / len(x), (
            (-g + penalty * theta) / len(x)
        ).ravel()

    res = minimize(
        loss,
        init.ravel(),
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"ftol": 1e-11, "gtol": 1e-6, "maxiter": 180},
    )
    assert res.success, res.message
    return res.x.reshape(init.shape)


def estimate(p, votes, y, seed):
    x = features(p)
    rng = np.random.default_rng(seed)
    banks = []
    for label in (0, 1):
        idx = np.flatnonzero(y == label)
        observed = votes[idx]
        shuffled = observed.copy()
        for group in np.array_split(np.argsort(p[idx], kind="stable"), 12):
            for j in range(votes.shape[1]):
                shuffled[group, j] = rng.permutation(observed[group, j])
            np.testing.assert_array_equal(shuffled[group].sum(0), observed[group].sum(0))
        banks.append(
            [
                marginal_fit(x[idx], v, factor)
                for v, factor in ((observed, False), (observed, True), (shuffled, True))
            ]
        )
    return np.array(banks)


def evidence(p, votes, models, order=31):
    x = features(p)
    return np.array([[parts(x, votes, theta, nodes(order)) for theta in group] for group in models])


def check():
    rng = np.random.default_rng(17)
    v = rng.integers(2, size=(18, 4))
    x = features(rng.uniform(0.05, 0.95, len(v)))
    th = rng.normal(size=(4, 4))
    direction = rng.normal(size=th.shape)
    quad = nodes(15)
    _, g = parts(x, v, th, quad, True)
    step = 1e-5
    fd = (parts(x, v, th + step * direction, quad) - parts(x, v, th - step * direction, quad)) / (2 * step)
    np.testing.assert_allclose(fd.sum(), (direction * g).sum(), rtol=1e-7, atol=1e-7)
    patterns = (np.arange(16)[:, None] >> np.arange(4)) % 2
    prob = np.exp(parts(np.tile(x[0], (16, 1)), patterns, th, quad)).sum()
    np.testing.assert_allclose(prob, 1.0, atol=1e-12)
    th[-1] = 0
    p = expit(x @ th[:-1])
    np.testing.assert_allclose(parts(x, v, th, quad), np.log(np.where(v, p, 1 - p)).sum(1), atol=1e-12)


def run():
    check()
    ids, y, center, known, late, votes, names, sources = inputs()
    held = np.full((2, len(MODES), len(y)), np.nan)
    fits = []
    split_record = []
    for k in range(5):
        _, q = get_rows(f"fold{k}")
        group = ids[q].astype("U4")
        splits = GroupKFold(n_splits=3, shuffle=True, random_state=371 + k)
        fold = np.full(len(q), -1)
        for b, (train, test) in enumerate(splits.split(q, groups=group)):
            assert not np.isin(group[train], group[test]).any()
            ii = q[train]
            jj = q[test]
            model = estimate(center[ii], votes[ii], y[ii], 8161 + 91 * k + b)
            held[:, :, jj] = evidence(center[jj], votes[jj], model)
            fold[test] = b
        assert (fold >= 0).all()
        split_record.append(dict(fold=k, rows=len(q), calibration_folds=np.bincount(fold).tolist()))
        fits.append(estimate(center[q], votes[q], y[q], 7281 + k))
        print("fold", k, flush=True)
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    result = dict(
        protocol=sha256(REPORT / "protocol.json"), voters=names, sources=sources, meta_folds=split_record
    )
    for scope, mask in (("overall", known), ("later", late)):
        q = np.flatnonzero(mask)
        ll = held[:, :, q]
        correct_ll = np.where(y[q][None, :] == 1, ll[1], ll[0])
        delta = np.clip(ll[1] - ll[0], -4, 4)
        result[scope] = {}
        for j, mode in enumerate(MODES):
            p = replay(center[q], 0.5, expit(delta[j]), 0.25, 1e-7)
            full = replay(center[q], 0.5, expit(delta[j]), 1.0, 1e-7)
            result[scope][mode] = dict(
                transfer=comparison(y[q], center[q], p),
                undamped=comparison(y[q], center[q], full),
                joint_vote_log_loss=float(-correct_ll[j].mean()),
            )
    overall = result["overall"]
    real = overall["factor"]
    result["eligible"] = bool(
        real["transfer"]["net"] > max(0, overall["shuffled"]["transfer"]["net"])
        and result["later"]["factor"]["transfer"]["net"] >= 0
        and real["joint_vote_log_loss"] < overall["independent"]["joint_vote_log_loss"]
    )
    fits = np.stack(fits)
    test = np.arange(len(y), len(ids))
    testll = np.stack([evidence(center[test], votes[test], model) for model in fits])
    ratio = logsumexp(testll[:, 1], axis=0) - logsumexp(testll[:, 0], axis=0)
    src = OUT / "prediction_evidence.npz"
    np.savez_compressed(
        src,
        ids=ids,
        models=fits,
        test_votes=votes[test],
        test_llr=ratio,
        oof_ll=held,
        names=names,
        known=known,
        protocol=result["protocol"],
    )
    result["evidence_sha256"] = sha256(src)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {k: (v["transfer"]["net"], v["joint_vote_log_loss"]) for k, v in overall.items()},
        result["eligible"],
        flush=True,
    )
    if not result["eligible"]:
        return
    with np.load(src) as z:
        reloaded = np.stack([evidence(center[test], z["test_votes"], m) for m in z["models"]])
        np.testing.assert_array_equal(reloaded, testll)
        delta = np.clip(z["test_llr"][1], -4, 4)
    old = np.full(len(test), 0.5)
    new = expit(delta)
    test_p = replay(center[test], old, new, 0.25, 1e-7)
    freeze(
        ids[test],
        center[test],
        old,
        new,
        test_p,
        result,
        version="rank_first_conditional_expert_votes",
        weight=0.25,
    )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        run()
