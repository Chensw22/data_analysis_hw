"""Use entropy-balanced neighbor weights for ordinary votes and teacher-adjusted votes."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import softmax, logsumexp, expit
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.booking_conformity_ranks_d04.run import OUT as PRIOR, spacing, readout, rank_features
from experiments.crossfit_name_effect_d05.run import scores
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.replicated_exclusion_d05.run import states
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "directional_donor_balance_d05"
REPORT = ROOT / "reports" / OUT.name
K = 32
LAMBDA = 1 / 16


def weights(v):
    rows, _, d = v.shape
    beta = np.zeros((rows, d))
    identity = LAMBDA * np.eye(d)
    for iteration in range(35):
        logits = (v @ beta[:, :, None])[:, :, 0]
        w = softmax(logits, axis=1)
        mean = (w[:, None] @ v)[:, 0]
        gradient = mean + LAMBDA * beta
        if np.max(abs(gradient)) < 2e-9:
            return w
        centered = v - mean[:, None]
        hessian = (centered.swapaxes(1, 2) * w[:, None]) @ centered + identity
        step = np.linalg.solve(hessian, gradient[:, :, None])[:, :, 0]
        scale = np.ones(rows)
        before = logsumexp(logits, axis=1) + 0.5 * LAMBDA * (beta**2).sum(1)
        descent = (gradient * step).sum(1)
        directional = (v @ step[:, :, None])[:, :, 0]
        for _ in range(20):
            trial = beta - scale[:, None] * step
            after = logsumexp(logits - scale[:, None] * directional, axis=1) + 0.5 * LAMBDA * (trial**2).sum(
                1
            )
            bad = after > before - 1e-4 * scale * descent + 1e-13
            if not bad.any():
                break
            scale[bad] *= 0.5
        beta = trial
    raise RuntimeError(f"Unconverged weight dual: maximum gradient {np.max(abs(gradient))}")


def intercept(w, labels, eta):
    target = K * (w * labels).sum(1) + 0.5
    low = np.full(len(w), -25.0)
    high = -low
    for _ in range(46):
        b = (low + high) / 2
        fitted = K * (w * expit(eta + b[:, None])).sum(1) + expit(b)
        low = np.where(fitted < target, b, low)
        high = np.where(fitted >= target, b, high)
    np.testing.assert_allclose(fitted, target, atol=1e-9)
    return b


def evidence(voting, labels, eta):
    k = voting.shape[1]
    return np.stack(
        [odds((k * (voting * labels).sum(1) + 0.5) / (k + 1)), intercept(voting, labels, eta)], axis=-1
    )


def inputs(tag, ids, y):
    source = ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    with np.load(source) as geom:
        t, q = geom["train"], geom["q"]
        positions = np.r_[t, q]
        z = np.full((len(ids), geom["coords"].shape[1]), np.nan)
        z[positions] = geom["coords"]
    with np.load(PRIOR / f"{tag}.npz") as a, np.load(PRIOR / f"{tag}_reversed.npz") as b:
        pos = pd.Index(ids)
        donor, cal, fit = [pos.get_indexer(a[n]) for n in ("donors", "calibration", "readout")]
        for field, name in (("donors", "donors"), ("calibration", "readout"), ("readout", "calibration")):
            np.testing.assert_array_equal(a[field], b[name])
        old = [a["real"], b["real"]]
        for packet in (a, b):
            np.testing.assert_array_equal(packet["ids"], ids[q])
            assert packet["geometry"].item() == sha256(source)
    roster = np.r_[donor, cal, fit]
    group = ids.astype("U4")
    assert np.isin(roster, t).all() and len(np.unique(group[roster])) == len(roster)
    assert not np.isin(group[t], group[q]).any()
    p, hashed = scores(tag, ids, t, q)
    eta = np.full(len(ids), np.nan)
    eta[positions] = odds(p)
    return t, q, z, donor, cal, fit, old, eta, np.r_[np.array([sha256(source)]), hashed]


def balanced(z, donor, ask, y, eta):
    tree = cKDTree(z[donor])
    rng = np.random.default_rng(9881)
    feats = []
    counts = []
    closeness = []
    for start in range(0, len(ask), 144):
        block = z[ask[start : start + 144]]
        dist, idx = tree.query(block, k=K, workers=1)
        index = donor[idx]
        delta = z[index] - block[:, None]
        labels = y[index]
        teachers = eta[index]
        reference = evidence(np.full(dist.shape, 1 / K), labels, teachers)
        perm = np.arange(K).reshape(4, 8) + np.zeros((len(block), 1, 1), int)
        perm = np.take_along_axis(perm, rng.random(perm.shape).argsort(axis=2), axis=2).reshape(len(block), K)
        scale = np.sqrt(np.mean(dist**2, axis=1, keepdims=True))
        form = []
        ess = []
        errors = []
        for divisor in (dist, scale):
            v = delta / divisor[:, :, None].clip(1e-12)
            w = weights(v)
            null = np.take_along_axis(w, perm, axis=1)
            np.testing.assert_allclose(w.reshape(-1, 4, 8).sum(2), null.reshape(-1, 4, 8).sum(2), atol=1e-12)
            form.append([evidence(a, labels, teachers) - reference for a in (w, null)])
            ess.append(1 / (w * w).sum(1))
            errors.append([np.linalg.norm((a[:, None] @ v)[:, 0], axis=1) for a in (w, null)])
        feats.append(form)
        counts.append(ess)
        closeness.append(errors)
    return np.concatenate(feats, axis=2), np.concatenate(counts, axis=1), np.concatenate(closeness, axis=2)


def calibrated_votes(radial, offset, features, cal, fit, q, y, state, old):
    ask = np.r_[cal, fit, q]
    a = np.arange(len(cal))
    b = np.arange(len(cal), len(cal) + len(fit))
    end = np.arange(len(cal) + len(fit), len(ask))
    probs = []
    for c, f, base in ((a, b, old[0]), (b, a, old[1])):
        query = np.r_[f, end]
        x = rank_features(radial[c], radial[query], y[ask[c]], state[ask[c]], state[ask[query]])
        ordinary = readout(x, offset[query], y[ask[f]], len(f))
        np.testing.assert_allclose(ordinary, base, rtol=1e-6, atol=4e-7)
        probs.append(
            [
                [readout(np.c_[x, p[query]], offset[query], y[ask[f]], len(f)) for p in form]
                for form in features
            ]
        )
    return np.array(probs)


def run(tag, ids, y, state):
    t, q, z, donor, cal, fit, old, eta, source = inputs(tag, ids, y)
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as record:
            np.testing.assert_array_equal(record["source"], source)
            assert record["protocol"].item() == proto
        return
    ask = np.r_[cal, fit, q]
    radial, offset = spacing(z, donor, y, ask)
    features, ess, err = balanced(z, donor, ask, y, eta)
    probs = calibrated_votes(radial, offset, features, cal, fit, q, y, state, old)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        donor=ids[donor],
        protocol=proto,
        source=source,
        base=old,
        p=probs,
        ess=ess[:, -len(q) :],
        imbalance=err[:, :, -len(q) :],
        features=features[:, :, -len(q) :],
    )
    tmp.replace(dest)
    print(tag, len(q), flush=True)


def verify():
    rng = np.random.default_rng(337)
    x = rng.normal(size=(20, 32, 7))
    x[:, 16:] = -x[:, :16]
    np.testing.assert_allclose(weights(x), 1 / 32, atol=1e-12)
    x += 0.6
    w = weights(x)
    np.testing.assert_allclose(w.sum(1), 1, atol=1e-12)
    assert np.all(np.linalg.norm((w[:, None] @ x)[:, 0], axis=1) < np.linalg.norm(x.mean(1), axis=1))
    np.testing.assert_allclose(weights(x[:, ::-1])[:, ::-1], w, atol=1e-12)
    targets = rng.integers(0, 2, size=w.shape)
    evidence_values = evidence(w, targets, np.zeros_like(w))
    np.testing.assert_allclose(evidence_values[:, 0], evidence_values[:, 1], atol=1e-10)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    state = states(ids)
    with threadpool_limits(1):
        verify()
        for tag in sys.argv[1:]:
            run(tag, ids, y, state)
