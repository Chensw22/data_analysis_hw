"""Isolate outcome-specific dependence while exactly preserving every marginal voter probability."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, logit, logsumexp
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.conditional_expert_votes_d06 import run as voters

REPORT = ROOT / "reports/expert_vote_dependence_d06"
OUT = ROOT / "artifacts/expert_vote_dependence_d06"


def marginal(intercept, loading, quad):
    u, log_w = quad
    conditional = expit(intercept[:, :, None] + loading[None, :, None] * u)
    return conditional @ np.exp(log_w), (conditional * (1 - conditional)) @ np.exp(log_w)


def restore(target, loading, quad):
    intercept = logit(target) * np.sqrt(1 + np.pi * loading**2 / 8)
    for _ in range(10):
        p, grad = marginal(intercept, loading, quad)
        delta = (target - p) / grad
        if np.max(np.abs(delta)) < 1e-9:
            break
        intercept += np.clip(delta, -4, 4)
    np.testing.assert_allclose(marginal(intercept, loading, quad)[0], target, atol=2e-10, rtol=0)
    return intercept


def pattern(v, intercept, loading, quad):
    u, log_w = quad
    logits = intercept[:, :, None] + loading[None, :, None] * u
    signed = (2 * v[:, :, None] - 1) * logits
    return logsumexp(log_w - np.logaddexp(0, -signed).sum(1), axis=1)


def likelihood(p, v, models):
    x = voters.features(p)
    quad = voters.nodes(31)
    result = np.empty((2, 2, 2, len(p)))
    for arm, index in enumerate((1, 2)):
        shared = models[:, index, -1].mean(0)
        for y in (0, 1):
            params = models[y, index]
            a = x @ params[:-1]
            target = marginal(a, params[-1], quad)[0]
            b = restore(target, shared, quad)
            result[arm, y, 0] = pattern(v, a, params[-1], quad)
            result[arm, y, 1] = pattern(v, b, shared, quad)
    return result


def contrast(ll):
    d = ll[:, 1] - ll[:, 0]
    return np.clip(d[:, 0] - d[:, 1], -4, 4)


def verify():
    rng = np.random.default_rng(661)
    v = (np.arange(32)[:, None] >> np.arange(5)) % 2
    quad = voters.nodes(31)
    first = rng.uniform(0, 3, 5)
    second = rng.uniform(0, 3, 5)
    a = rng.normal(size=(1, 5))
    target = marginal(a, first, quad)[0]
    b = restore(target, second, quad)
    for loc, l in ((a, first), (b, second)):
        mass = np.exp(pattern(v, loc, l, quad))
        np.testing.assert_allclose(mass.sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(mass @ v, target[0], atol=1e-10)


def main():
    verify()
    ids, y, center, known, late, votes, names, sources = voters.inputs()
    source = voters.OUT / "prediction_evidence.npz"
    original = json.loads((voters.REPORT / "results.json").read_text())
    assert voters.sha256(source) == original["evidence_sha256"]
    held = np.full((2, 2, 2, len(y)), np.nan)
    with np.load(source) as z:
        full_fits = z["models"]
        first_ll = z["oof_ll"]
        np.testing.assert_array_equal(z["ids"], ids)
    for k in range(5):
        _, q = voters.get_rows(f"fold{k}")
        gs = ids[q].astype("U4")
        splitter = GroupKFold(n_splits=3, shuffle=True, random_state=371 + k)
        for b, (train, test) in enumerate(splitter.split(q, groups=gs)):
            assert not np.isin(gs[train], gs[test]).any()
            ix = q[train]
            ask = q[test]
            models = voters.estimate(center[ix], votes[ix], y[ix], 8161 + 91 * k + b)
            held[:, :, :, ask] = likelihood(center[ask], votes[ask], models)
        for arm, index in enumerate((1, 2)):
            np.testing.assert_allclose(held[arm, :, 0][:, q], first_ll[:, index][:, q], atol=1e-8)
        print(k, flush=True)
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    result = dict(protocol=voters.sha256(REPORT / "protocol.json"), source=voters.sha256(source))
    for name, mask in [
        ("overall", known),
        ("later", late),
        ("reference_yes", known & (center[: len(y)] >= 0.5)),
        ("reference_no", known & (center[: len(y)] < 0.5)),
        ("margin_0.1", known & (np.abs(center[: len(y)] - 0.5) < 0.1)),
    ]:
        ix = np.flatnonzero(mask)
        ll = held[:, :, :, ix]
        delta = contrast(ll)
        result[name] = {}
        for j, arm in enumerate(("real", "shuffled")):
            observed = np.where(y[ix][None, :] == 1, ll[j, 1], ll[j, 0])
            updated = voters.replay(center[ix], 0.5, expit(delta[j]), 0.25, 1e-7)
            result[name][arm] = dict(
                transfer=voters.comparison(y[ix], center[ix], updated),
                class_specific_joint_nll=float(-observed[0].mean()),
                shared_joint_nll=float(-observed[1].mean()),
            )
    real = result["overall"]["real"]
    result["eligible"] = bool(
        real["transfer"]["net"] > max(0, result["overall"]["shuffled"]["transfer"]["net"])
        and result["later"]["real"]["transfer"]["net"] >= 0
        and real["class_specific_joint_nll"] < real["shared_joint_nll"]
    )
    q = np.arange(len(y), len(ids))
    ll = logsumexp(np.stack([likelihood(center[q], votes[q], m) for m in full_fits]), axis=0) - np.log(
        len(full_fits)
    )
    save = OUT / "evidence.npz"
    np.savez_compressed(
        save,
        held=held,
        known=known,
        test=ll,
        ids=ids,
        test_scores=contrast(ll),
        source=result["source"],
        protocol=result["protocol"],
    )
    result["evidence_sha256"] = voters.sha256(save)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["overall"], result["eligible"], flush=True)
    if result["eligible"]:
        with np.load(save) as z:
            d = contrast(z["test"])[0]
            np.testing.assert_array_equal(d, z["test_scores"][0])
        old = np.full(len(q), 0.5)
        new = expit(d)
        pred = voters.replay(center[q], old, new, 0.25, 1e-7)
        voters.freeze(
            ids[q],
            center[q],
            old,
            new,
            pred,
            result,
            version="rank_first_expert_vote_dependence",
            weight=0.25,
        )


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
