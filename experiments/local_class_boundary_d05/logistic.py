"""Cross-fit local logistic slopes and estimate the query intercept from different donors."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.spatial import cKDTree
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.directional_donor_balance_d05.run import inputs, calibrated_votes, spacing, states, odds
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "crossfit_local_logistic_d05"
REPORT = ROOT / "reports" / OUT.name
PENALTY = 1.5


def slopes(v, y, offset):
    n, k, d = v.shape
    x = np.concatenate([np.ones((n, k, 1)), v], axis=2)
    ridge = np.r_[0.0, np.full(d, PENALTY)]
    b = np.zeros((n, d + 1))
    for _ in range(30):
        eta = offset + (x @ b[:, :, None])[:, :, 0]
        p = expit(eta)
        s = expit(b[:, 0])
        grad = ((p - y)[:, None] @ x)[:, 0] + ridge * b
        grad[:, 0] += s - 0.5
        if abs(grad).max() < 1e-8:
            return b[:, 1:]
        h = (x.swapaxes(1, 2) * (p * (1 - p))[:, None]) @ x + np.diag(ridge)
        h[:, 0, 0] += s * (1 - s)
        step = np.linalg.solve(h, grad[:, :, None])[:, :, 0]
        rate = np.ones(n)

        def loss(eta, b):
            return (
                (np.logaddexp(0, eta) - y * eta).sum(1)
                + np.logaddexp(0, b[:, 0])
                - 0.5 * b[:, 0]
                + 0.5 * ((b * b) * ridge).sum(1)
            )

        old = loss(eta, b)
        move = (x @ step[:, :, None])[:, :, 0]
        direction = (step * grad).sum(1)
        for _ in range(18):
            new = b - rate[:, None] * step
            bad = loss(eta - rate[:, None] * move, new) > old - 1e-4 * rate * direction + 1e-13
            if not bad.any():
                break
            rate[bad] *= 0.5
        b = new
    raise RuntimeError("Newton iteration for local slopes did not converge")


def intercept(offset, y):
    lo = np.full(len(y), -45.0)
    hi = -lo
    target = y.sum(1) + 0.5
    for _ in range(44):
        a = (lo + hi) / 2
        mass = expit(offset + a[:, None]).sum(1) + expit(a)
        lo = np.where(mass < target, a, lo)
        hi = np.where(mass >= target, a, hi)
    np.testing.assert_allclose(mass, target, atol=1e-9)
    return a


def extract(z, donor, ask, y, eta):
    tree = cKDTree(z[donor])
    rng = np.random.default_rng(9883)
    out = []
    for start in range(0, len(ask), 96):
        xs = z[ask[start : start + 96]]
        dist, ix = tree.query(xs, k=32, workers=1)
        index = donor[ix]
        rays = (z[index] - xs[:, None]) / np.sqrt((dist**2).mean(1))[:, None, None].clip(1e-12)
        label = y[index]
        teachers = eta[index]
        arms = []
        for left, right in (
            (np.arange(0, 32, 2), np.arange(1, 32, 2)),
            (np.arange(1, 32, 2), np.arange(0, 32, 2)),
        ):
            perm = np.take_along_axis(
                np.broadcast_to(left.reshape(4, 4), (len(xs), 4, 4)),
                rng.random((len(xs), 4, 4)).argsort(2),
                axis=2,
            )
            sham = rays[np.arange(len(xs))[:, None], perm.reshape(len(xs), -1)]
            feat = []
            for offset in (np.zeros_like(teachers), teachers):
                base = intercept(offset[:, right], label[:, right])
                inc = []
                for v in (rays[:, left], sham):
                    b = slopes(v, label[:, left], offset[:, left])
                    linear = (rays[:, right] @ b[:, :, None])[:, :, 0]
                    inc.append(intercept(offset[:, right] + linear, label[:, right]) - base)
                feat.append(inc)
            arms.append(np.stack(feat, axis=-1))
        out.append(arms)
    return np.concatenate(out, axis=2)


def run(tag, ids, y, state):
    t, q, z, donor, cal, fit, old, eta, source = inputs(tag, ids, y)
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as a:
            np.testing.assert_array_equal(source, a["source"])
            assert a["protocol"].item() == proto
        return
    ask = np.r_[cal, fit, q]
    radial, offset = spacing(z, donor, y, ask)
    features = extract(z, donor, ask, y, eta)
    p = calibrated_votes(radial, offset, features, cal, fit, q, y, state, old)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        donor=ids[donor],
        cal=ids[cal],
        fit=ids[fit],
        source=source,
        protocol=proto,
        p=p,
        base=old,
        features=features[:, :, -len(q) :],
    )
    tmp.replace(dest)
    print(tag, len(q), flush=True)


def verify():
    from scipy.optimize import minimize

    rng = np.random.default_rng(576)
    x = rng.normal(size=(9, 16, 7))
    y = rng.integers(0, 2, (9, 16))
    offset = rng.normal(size=y.shape)
    b = slopes(x, y, offset)
    np.testing.assert_allclose(slopes(x, 1 - y, -offset), -b, atol=1e-11)
    uniform = intercept(np.zeros_like(offset), y)
    np.testing.assert_allclose(uniform, odds((y.sum(1) + 0.5) / 17), atol=1e-10)

    def loss(param):
        eta = offset[0] + param[0] + x[0] @ param[1:]
        return (
            (np.logaddexp(0, eta) - y[0] * eta).sum()
            + np.logaddexp(0, param[0])
            - 0.5 * param[0]
            + PENALTY * 0.5 * (param[1:] @ param[1:])
        )

    fit = minimize(loss, np.zeros(8), method="BFGS", options={"gtol": 1e-7})
    np.testing.assert_allclose(fit.x[1:], b[0], atol=1e-6)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    with threadpool_limits(1):
        verify()
        state = states(ids)
        for tag in sys.argv[1:]:
            run(tag, ids, y, state)
