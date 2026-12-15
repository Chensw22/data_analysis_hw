"""Match all individual fare probabilities before adding labeled orders to the deck model."""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit, log_ndtr, ndtr
from threadpoolctl import threadpool_limits
from experiments.local_d15 import track_probit as tp

PROTOCOL = "d7cc15f6"
NAMES = ("matched", "half", "reversed", "no_evidence", "odds_delta")


def partition(ctx, x):
    return tp.rr.dp.partition(ctx, expit(-x), expit(x))


def objective(step, ctx, prior, target, scale):
    field = prior + step * scale
    normalizer, marginal = partition(ctx, field)
    # Restore the local normalizers of the unnormalized high-track weights.
    value = normalizer + np.logaddexp(0, field).sum() - field @ target
    return value, (marginal - target) * scale


def match(ctx, prior, target):
    scale = 1 / np.sqrt(np.maximum(1e-5, target * (1 - target)))
    args = (ctx, prior, target, scale)
    opt = minimize(
        objective,
        np.zeros_like(target),
        args=args,
        method="L-BFGS-B",
        jac=True,
        options=dict(maxiter=800, maxls=40, maxcor=25, ftol=1e-14, gtol=1e-8),
    )
    field = prior + opt.x * scale
    actual = partition(ctx, field)[1]
    diff = abs(actual - target)
    assert opt.success and diff.max() < 1e-5, (opt.message, diff.max())
    return field, actual, dict(steps=int(opt.nit), max_error=float(diff.max()))


def compare(theta, material, t, labels, q):
    x, z, v, ctx, prior = material
    score = x @ theta[: x.shape[1]]
    high = score + 3 * theta[-1]
    direct = v + z @ theta[x.shape[1] : -1]
    target = expit(direct)
    field, base, info = match(ctx, prior, target)
    assert not np.intersect1d(t, q).size
    sign = 2.0 * labels - 1

    def update(logits, direction=1):
        # The posterior uses the likelihood ratio at training rows only.
        evidence = np.zeros_like(logits)
        evidence[t] = log_ndtr(direction * sign * high[t]) - log_ndtr(direction * sign * score[t])
        assert not evidence[q].any()
        return evidence

    forward = update(field)
    reverse = update(field, -1)
    a, b, c, start, stop = [
        partition(ctx, u)[1][q]
        for u in (field + forward, field + 0.5 * forward, field + reverse, prior, prior + forward)
    ]
    approx = expit(direct[q] + logit(stop) - logit(start))
    w = np.stack([target[q], a, b, c, base[q], approx])
    prob = ndtr(score[q]) + w * (ndtr(high[q]) - ndtr(score[q]))
    tp.cv.equal(prob[0] >= 0.5, prob[4] >= 0.5)
    info["posterior_delta"] = float(abs(a - target[q]).mean())
    info["over_01"] = int((abs(a - target[q]) > 0.1).sum())
    return prob, info


if __name__ == "__main__":
    with threadpool_limits(1):
        tp.run(compare, NAMES, PROTOCOL, "matched_tracks.json")
