"""Condition a rounded log-logistic mixture on the feasible integer ray of an exact composition."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, log_expit, logsumexp, softmax
from kaggle_workflow import sha256
from experiments.discrete_basket_likelihood_d05.evaluate import OUT, REPORT
from experiments.budget_edge_density_d05.evaluate import evaluate
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta


def norm(w, mu, s, d, tol=2e-5):
    # Bounds are summed componentwise, so a negligible component need not be in its decreasing tail.
    n = len(d)
    result = np.ones(n)
    error = np.zeros(n)
    terms = np.zeros(n, int)
    d = np.asarray(d, dtype=float)
    shape = np.minimum(s, 0.999999999)
    mode = np.where(s < 1, np.exp(mu + shape * (np.log1p(-shape) - np.log1p(shape))), 0)
    active = np.flatnonzero(d > 1)
    total = np.zeros(n)
    k = 0
    batch = 32
    while len(active):
        end = k + batch
        for rows in np.array_split(active, max(1, (len(active) + 63) // 64)):
            v = d[rows, None] * np.arange(k + 1, end + 1)
            l = np.log(v - 0.5)[:, :, None]
            h = np.log(v + 0.5)[:, :, None]
            loc, sc = mu[rows, None, :], s[rows, None, :]
            density = expit((h - loc) / sc) * expit((loc - l) / sc) * (-np.expm1(-(h - l) / sc))
            total[rows] += np.einsum("nbk,nk->n", density, w[rows])
        near = d[active, None] * end
        after = expit((mu[active] - np.log(near + 0.5)) / s[active])
        later = expit((mu[active] - np.log(near + d[active, None] - 0.5)) / s[active])
        decreasing = near - 0.5 >= mode[active]
        low = np.sum(w[active] * np.where(decreasing, later / d[active, None], 0), axis=1)
        high = np.sum(w[active] * np.where(decreasing, after / d[active, None], after), axis=1)
        assert (high >= low - 1e-15).all()
        bound = (high - low) / np.maximum(total[active] + low, 1e-300)
        ready = bound <= tol
        idx = active[ready]
        result[idx] = total[idx] + 0.5 * (low[ready] + high[ready])
        error[idx] = bound[ready]
        terms[idx] = end
        active = active[~ready]
        k = end
        batch = min(512, 2 * batch)
        assert k < 524288, (len(active), k)
    assert ((result > 0) & (result <= 1 + 1e-12)).all()
    return result, error, terms


def interval(w, mu, s, n, width):
    lo = np.log(n - width / 2)[:, None]
    hi = np.log(n + width / 2)[:, None]
    upper = (hi - mu) / s
    b = log_expit(upper) + log_expit((mu - lo) / s) + np.log(-np.expm1((lo - hi) / s))
    return logsumexp(np.log(w) + np.where((n == width)[:, None], log_expit(upper), b), axis=1)


def verify():
    w = np.array([[0.3, 0.7], [0.4, 0.6], [0.8, 0.2]])
    mu = np.log([[7, 38], [20, 200], [1, 9]])
    s = np.array([[0.23, 0.13], [0.15, 0.21], [0.1, 0.36]])
    d = np.array([1, 7, 223])
    z, b, _ = norm(w, mu, s, d)
    for j in (1, 2):
        n = d[j] * np.arange(1, 20001)
        exact = np.exp(
            interval(
                np.broadcast_to(w[j], (len(n), 2)),
                np.broadcast_to(mu[j], (len(n), 2)),
                np.broadcast_to(s[j], (len(n), 2)),
                n,
                np.ones(len(n)),
            )
        ).sum()
        assert abs(exact - z[j]) <= b[j] * z[j] + 1e-12
    assert z[0] == 1


def compute(tag, shuffled=False):
    tag = tag + ("_shuffled" if shuffled else "")
    source = OUT / f"{tag}_parameters.npz"
    dest = OUT / f"{tag}_lattice.npz"
    with np.load(source) as z, np.load(OUT / f"{tag}.npz") as ref:
        assert z["source"].item() == sha256(OUT / f"{tag}.npz")
        ids = z["ids"]
        q = z["active"]
        p = z["params"].astype(float)
        d = z["denom"]
        amount = z["integer"]
        center = z["center"]
        sd = z["sd"]
        raw = ref["ll"]
    assert (amount % d == 0).all()
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(source)
        return
    exact = np.empty_like(raw)
    nearest = exact.copy()
    error = 0.0
    work = 0
    max_diff = 0.0
    for a in range(3):
        for c in (0, 1):
            for j in (0, 1):
                logits, u, sig = p[a, c, :, j].transpose(1, 0, 2)
                w = softmax(logits, axis=1)
                mu = center[j] + sd[j] * u
                scale = sd[j] * (0.04 + np.logaddexp(0, sig))
                rr = interval(w, mu, scale, amount[:, j], np.ones(len(q)))
                diff = float(np.max(abs(rr - raw[a, c, :, j])))
                # Archived integral used float32 transformed boundaries.
                assert diff < 0.03, diff
                max_diff = max(max_diff, diff)
                normed, err, n = norm(w, mu, scale, d[:, j])
                exact[a, c, :, j] = rr - np.log(normed)
                nearest[a, c, :, j] = interval(w, mu, scale, amount[:, j], d[:, j])
                assert np.max(exact[a, c, :, j]) < 2e-5
                singleton = d[:, j] == 1
                np.testing.assert_allclose(exact[a, c, singleton, j], nearest[a, c, singleton, j], atol=1e-10)
                error = max(error, float(err.max()))
                work = max(work, int(n.max()))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids,
        active=q,
        exact=exact,
        nearest=nearest,
        error=error,
        terms=work,
        original_precision=max_diff,
        source=sha256(source),
        protocol=sha256(REPORT / "lattice_protocol.json"),
    )
    tmp.replace(dest)
    print(tag, work, error, flush=True)


def estimate(ll, base, direct):
    delta = ll[1:] - ll[:1]
    a, b = (delta[:, 1] - delta[:, 0]).transpose(2, 0, 1)
    return expit(base + shared_delta(shared_delta(a, b), direct))


def read(tag, kind, data, ids, y, t, q):
    ix = q[data[3][q]]
    with np.load(OUT / f"{tag}_lattice.npz") as z, np.load(OUT / f"{tag}.npz") as ref:
        np.testing.assert_array_equal(z["ids"], ids[ix])
        np.testing.assert_array_equal(ref["t"], t)
        np.testing.assert_array_equal(ref["q"], q)
        assert z["source"].item() == sha256(OUT / f"{tag}_parameters.npz") and z["protocol"].item() == sha256(
            REPORT / "lattice_protocol.json"
        )
        p0, pa, pb, pab = ref["head"]
        base = odds(pa) + odds(pb) - odds(p0)
        direct = odds(pab) - base
        before = estimate(ref["ll"], base, direct)
        ll = z["exact"]
        after, nearest = [estimate(v, base, direct) for v in (ll, z["nearest"])]
        delta = np.stack([odds(after) - odds(before), odds(nearest) - odds(before)])
        merged = shared_delta(*delta)
        proper = logsumexp(ll[1:] + ll[0, :, :, ::-1], axis=3) - np.log(2)
        diag = dict(
            max_relative_normalizer_bound=z["error"].item(),
            max_terms=z["terms"].item(),
            max_old_float32_log_mass_difference=z["original_precision"].item(),
        )
    return ix, before, expit(odds(before) + np.concatenate([merged[None], delta])), proper, diag


if __name__ == "__main__":
    verify()
    for tag in (a for a in sys.argv[1:] if a != "--shuffled"):
        if tag == "evaluate":
            evaluate(
                "lattice",
                read,
                OUT,
                REPORT,
                "lattice_protocol.json",
                ("shared", "conditioned", "rounded"),
                "rank_first_feasible_basket_likelihood",
                "_lattice",
            )
        else:
            compute(tag, shuffled="--shuffled" in sys.argv)
