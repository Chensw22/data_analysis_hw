"""Value external training examples by a held-target influence gradient and refit the outcome model."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.solo_kernel_balance_d05.worker import encode, featuremap
from experiments.solo_domain_transport_d05.worker import ART, CATEGORIES, fit, load_manifest, sha256

OUT = ART / "solo_donor_influence_d05"
REPORT = ROOT / "reports" / OUT.name


def optimize(x, y, w, ridge, start=None):
    def loss(b):
        f = x @ b
        objective = w @ (np.logaddexp(0, f) - y * f) + 0.5 * (ridge * b) @ b
        gradient = x.T @ (w * (expit(f) - y)) + ridge * b
        return objective, gradient

    initial = np.zeros(x.shape[1]) if start is None else start
    opt = minimize(
        loss, initial, jac=True, method="L-BFGS-B", options={"maxiter": 600, "ftol": 1e-15, "gtol": 1e-7}
    )
    assert opt.success, opt.message
    return opt.x


def direction(x, y, w, src, guide, learn):
    z = x[learn]
    label = y[learn]
    wt = w[learn]
    ridge = np.full(x.shape[1], 2.0)
    ridge[0] = 0.01
    b = optimize(z, label, wt, ridge)
    p = expit(z @ b)
    g = x[guide].T @ (expit(x[guide] @ b) - y[guide]) / len(guide)
    h = z.T @ ((wt * p * (1 - p))[:, None] * z) + np.diag(ridge)
    inv = solve(h, g, assume_a="pos")
    key = np.searchsorted(learn, src)
    np.testing.assert_array_equal(learn[key], src)
    projection = x[src] @ inv
    influence = (p[key] - y[src]) * projection
    assert np.isfinite(influence).all()
    standardized = np.empty(len(src))
    for c in (0, 1):
        flag = y[src] == c
        vals = influence[flag]
        standardized[flag] = ((vals - vals.mean()) / vals.std()).clip(-1.5, 1.5)
    # Perturb the whole donor mass in a class-centered direction. First-order loss change is analytic.
    perturb = wt[key] * standardized
    for c in (0, 1):
        flag = y[src] == c
        perturb[flag] -= wt[key[flag]] * perturb[flag].sum() / wt[key[flag]].sum()
    expected = -influence @ perturb
    eps = 0.015
    losses = []
    for sign in (-1, 1):
        up = wt.copy()
        up[key] += sign * eps * perturb
        assert up.min() > 0
        changed = optimize(z, label, up, ridge, start=b)
        lp = x[guide] @ changed
        losses.append(np.mean(np.logaddexp(0, lp) - y[guide] * lp))
    measured = (losses[1] - losses[0]) / (2 * eps)
    assert expected < 0 and np.isclose(expected, measured, rtol=0.012, atol=3e-6), (expected, measured)
    return influence, standardized, [expected, measured], projection


def run(tag):
    x, y, groups, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    ix = q[size[q] == 1]
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["protocol"].item() == sha256(REPORT / "protocol.json")
            np.testing.assert_array_equal(z["ids"], ids[ix])
        return
    assert not np.intersect1d(groups[t], groups[q]).size
    solo = np.flatnonzero(size[t] == 1)
    src = np.flatnonzero(size[t] > 1)
    rng = np.random.default_rng(1711)
    parts = np.array_split(rng.permutation(solo), 2)
    raw = x.iloc[t]
    label = y[t]

    def masses(s):
        wt = 1 / size[t]
        for c in (0, 1):
            flag = src[label[src] == c]
            wt[flag] *= (label[s] == c).sum() / wt[flag].sum()
        return wt

    base = masses(solo)
    result = [fit(raw, label, base, 450).predict_proba(x.iloc[ix])[:, 1]]
    values = []
    checks = []
    weights = []
    for k, guide in enumerate(parts):
        background = parts[1 - k]
        learn = np.sort(np.r_[src, background])
        assert not np.intersect1d(groups[t[guide]], groups[t[learn]]).size
        v = featuremap(encode(raw, learn), learn, 411)
        phi = np.column_stack([np.ones(len(v)), v])
        influence, adjust, d, _ = direction(phi, label, masses(background), src, guide, learn)
        values.append(influence)
        checks.append(d)
        cells = pd.DataFrame(
            dict(y=label[src], home=raw.HomePlanet.to_numpy()[src], sleep=raw.CryoSleep.to_numpy()[src])
        )
        fake = adjust.copy()
        for pos in cells.groupby(list(cells), sort=True).indices.values():
            fake[pos] = rng.permutation(adjust[pos])
        for choice in (adjust, fake):
            wt = base.copy()
            wt[src] *= np.exp(0.5 * choice)
            for c in (0, 1):
                use = src[label[src] == c]
                wt[use] *= base[use].sum() / wt[use].sum()
                np.testing.assert_allclose(wt[use].sum(), base[use].sum(), atol=1e-9)
            weights.append(wt)
            result.append(fit(raw, label, wt, 450).predict_proba(x.iloc[ix])[:, 1])
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=label,
        source=src,
        guide_a=parts[0],
        guide_b=parts[1],
        scores=result,
        weights=weights,
        influences=values,
        finite_differences=checks,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag)
