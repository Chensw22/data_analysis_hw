"""Estimate position effects from differences between potential predictions of the same passenger."""

import json
import numpy as np
from scipy.special import expit, logit, ndtr, ndtri
from threadpoolctl import threadpool_limits
from experiments.local_d15 import port_rotations as pr
from experiments.local_d15.inner_size import paired

PROTOCOL = "fd9428ca"
NAMES = ("both", "port", "starboard", "flat_port", "logit")
cv = pr.cv


def project(number, p, link, inverse):
    u = (number - 950) / 150
    X = np.stack([np.ones_like(u), u, u * u - 1], axis=2) * np.exp(-0.5 * u * u)[:, :, None]
    Y = link(p)
    A = X - X.mean(1, keepdims=True)
    b = Y - Y.mean(1, keepdims=True)
    beta, _, rank, _ = np.linalg.lstsq(A.reshape(-1, 3), b.ravel(), rcond=None)
    assert rank == 3
    # Each passenger contributes all six pairwise contrasts as an independent numerical check.
    j, k = np.triu_indices(4, 1)
    dif = (X[:, j] - X[:, k]).reshape(-1, 3)
    rhs = (Y[:, j] - Y[:, k]).ravel()
    other = np.linalg.solve(dif.T @ dif, dif.T @ rhs)
    np.testing.assert_allclose(other, beta, atol=1e-10, rtol=0)
    val = Y.mean(1) + A[:, 0] @ beta
    fitted = X[:, 0] @ other + (Y - X @ other).mean(1)
    np.testing.assert_allclose(val, fitted, atol=1e-10, rtol=0)
    r2 = 1 - np.sum((b - A @ beta) ** 2) / np.sum(b**2)
    return inverse(val), inverse(Y.mean(1)), dict(beta=beta.round(6).tolist(), r2=round(float(r2), 6))


def smooth(x, g, f, port, starboard, mean):
    _, span = pr.roster(x, g)
    out = np.tile(mean[0], (len(NAMES), 1))
    checks = {}
    for label, idx in (("P", port), ("S", starboard)):
        checks[label] = []
        for k in np.unique(f):
            j = idx[f[idx] == k]
            pos = pr.rotate(x.iloc[j], span[j]).CabinNumber.to_numpy().reshape(4, -1).T
            v, base, diag = project(pos, mean[:, j].T, ndtri, ndtr)
            alt, _, check = project(pos, mean[:, j].T, logit, expit)
            out[0, j] = v
            out[1 if label == "P" else 2, j] = v
            out[3, j] = base if label == "P" else v
            out[4, j] = alt
            checks[label].append(dict(held=len(j), probit=diag, logit=check))
    return out, checks


def run():
    x, y, g, ids = pr.b.load_manifest()
    n = len(y)
    final, ranked, f, left, right, all_p, _, _, _ = pr.rotations(3, x, y, g, ids)
    mean = all_p.mean(0)
    i = np.r_[left, right]
    smooth_p, details = smooth(x, g, f, left, right, mean)
    raw = np.tile(final, (len(NAMES), 1))
    s = ranked[i] + 0.5 * (smooth_p[:, i] - mean[0, i])
    raw[:, i] = expit(logit(final[i]) + logit(s) - logit(ranked[i]))
    cv.equal(raw[0, left], raw[1, left])
    cv.equal(raw[0, right], raw[2, right])
    assert ((raw > 0) & (raw < 1)).all()
    stats, ok = cv.up.sleep_propensity.assess(y, g, [(final, raw)], NAMES)
    native = [paired(y, i, mean[0], q) for q in smooth_p]
    full = [paired(y, np.arange(n), final, q) for q in raw]
    assert full[0]["net"] == full[1]["net"] + full[2]["net"]
    passed = ok and all(a[0][metric] > 0 for a in [native, full] for metric in ("net", "log_gain"))
    report = dict(
        protocol=PROTOCOL,
        source=pr.PROTOCOL,
        methods=NAMES,
        within_fold=details,
        native=native,
        combined=full,
        stats=stats,
        order=["estimate", "lower", "upper"],
        advance=passed,
        limits="Each estimate uses predictions from one held fold and no held outcomes. The model uses the test cohort's covariates at prediction time. Reused development data.",
    )
    print(native[0], full[0], passed)
    (cv.REPORT / "port_curve.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
