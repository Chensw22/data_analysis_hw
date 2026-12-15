"""Check density-based spacings and separate persistence for two latent fare tracks."""

import json
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from experiments.local_d14 import deck_process as d
from experiments.local_d14.deck_process import REPORT, up

NAMES = ("density", "shared", "separate", "rank")
SEED = 20270206


def integrate(prior, obs, keep, lo, hi, only_ll=False):
    a = lo[:, None, None] * obs[:, :, None]
    b = hi[:, None, None] * obs[:, None, :]
    emission = a + b
    left = d.scan(emission, keep, prior)
    mass = np.log((left * emission).sum((1, 2))).sum()
    if only_ll:
        return mass
    reverse = np.vstack([np.zeros(2), keep[:0:-1]])
    right = d.scan(emission[::-1], reverse, prior)[::-1]
    pair = left * right / np.outer(prior, prior)
    norm = (pair * emission).sum((1, 2))
    return mass, (pair * b).sum((1, 2)) / norm, pair / norm[:, None, None]


def sorted_fields(bank, arrays):
    idx, _, visible, seq = bank
    order, gap = seq[0]
    k = idx[order]
    deck = visible.argmax(1)[order]
    # Use midranks: duplicates always share one coordinate.
    rank = rankdata(np.cumsum(np.r_[0.0, gap[1:]]))
    delta = np.r_[np.inf, np.diff(rank)]
    assert np.array_equal(gap == 0, delta == 0)
    return k, deck, (np.sqrt(gap * delta), gap, gap, delta), arrays[2][k], arrays[3][k]


def context(params, prior, deck, space, mask):
    error = expit(params[2])
    distance = space[:, None] if space.ndim == 1 else space
    keep = np.exp(-distance / np.exp(params[3:]))
    if keep.shape[1] == 1:
        keep = keep.repeat(2, axis=1)
    obs = (1 - error) * np.eye(3)[deck] + error * prior[deck, None]
    obs[mask] = 1.0
    return prior, obs, keep


def fit(fields, variant, mask):
    _, deck, dist, u, Q = fields
    prior = np.bincount(deck[~mask], minlength=3) / (~mask).sum()

    def terms(x):
        return context(x, prior, deck, dist[variant], mask), expit(u + x[0] + x[1] * Q)

    def loss(x):
        ctx, w = terms(x)
        return -integrate(*ctx, 1 - w, w, only_ll=True)

    sizes = 1 if variant == 1 else 2
    opt = minimize(
        loss,
        [0.0, 1.0, -3.0] + [np.log(25)] * sizes,
        method="L-BFGS-B",
        bounds=[(-4, 4), (-3, 3), (-12, -0.1)] + [(-3, 7)] * sizes,
    )
    assert opt.success, opt.message
    ctx, w = terms(opt.x)
    spec = dict(
        offset=opt.x[0], slope=opt.x[1], error=expit(opt.x[2]), width=np.exp(opt.x[3:]).tolist(), ll=-opt.fun
    )
    if not mask.any():
        return spec, ctx
    ll, _, pairs = integrate(*ctx, 1 - w, w)
    np.testing.assert_allclose(ll, -opt.fun, atol=1e-7)
    joint = pairs[mask]
    weight = w[mask, None]
    p = (1 - weight) * joint.sum(2) + weight * joint.sum(1)
    p = p * (1 - spec["error"]) + spec["error"] * prior
    np.testing.assert_allclose(p.sum(1), 1, atol=1e-11)
    return spec, p


def evaluate(books, fields, assignment):
    k, deck, *_ = fields
    split = assignment[k]
    result = {}
    for j, name in enumerate(NAMES):
        pred = np.full((len(deck), 3), np.nan)
        widths = []
        for fold in range(4):
            mask = split == fold
            assert not np.intersect1d(books[k[mask]], books[k[~mask]]).size
            spec, p = fit(fields, j, mask)
            pred[mask] = p
            widths.append(np.round(spec["width"], 3).tolist())
        score = np.log(pred[np.arange(len(deck)), deck])
        assert np.isfinite(score).all()
        hit = pred.argmax(1) == deck
        result[name] = dict(
            n=len(deck),
            correct=int(hit.sum()),
            ll=float(score.sum().round(5)),
            width=widths,
            by_fold_hit=np.bincount(split, hit).astype(int).tolist(),
            by_fold_ll=np.bincount(split, score).round(5).tolist(),
        )
        print(name, len(deck), hit.sum(), round(score.sum(), 3), widths, flush=True)
    return result


def transport(x, y, g, ids, base, rows, arrays, fields):
    n = len(y)
    prior = json.loads((REPORT / "deck_fit.json").read_text())
    positions = np.concatenate([a[0] for a in fields])
    inactive = np.setdiff1d(np.arange(len(rows)), positions)
    active = np.sort(positions[rows[positions] < n])
    i = rows[rows < n]
    targets = i[active]
    assert len(targets) == prior["n"]
    settings, blocks = [], []
    for v in fields:
        cfg, ctx = fit(v, 0, np.zeros(len(v[0]), bool))
        settings.append(cfg)
        blocks.append((v[0], *ctx))
    new = inactive, blocks
    ref = d.context(list(d.layouts(x, g, rows)), len(rows), prior["settings"])
    up.equal(inactive, ref[0])
    X, Z, U, Q = arrays
    data = X, np.c_[Z[:, :31], 0.5 * Z[:, :3] * Q[:, None]], U, Q
    counts, single, parts = [], [], []
    for num, (key, p) in enumerate(zip(up.PANELS, base, strict=True)):
        fold = up.late_transfer.inputs(key, ids, g, n)[0][i]
        out = np.full((2, len(i)), np.nan)
        for f in np.unique(fold):
            t, q = np.where(fold != f)[0], np.where(fold == f)[0]
            assert not np.intersect1d(g[i[t]], g[i[q]]).size
            labels = y[i[t]]
            b = d.ps.coefficients(data, t, labels, "conditional")[0]
            for j, ctx in enumerate((ref, new)):
                out[j, q] = d.train_track(data, ctx, t, q, labels, b)
        values = out[:, active]
        assert np.isfinite(values).all()
        counts.append(((values >= 0.5) == y[targets]).sum(1).tolist())
        assert counts[-1][0] == prior["correct"][num][2]
        print(key, counts[-1], flush=True)
        single.append((values[0], values[1:]))
        blend = np.tile(p, (2, 1))
        blend[:, targets] = 0.75 * p[targets] + 0.25 * values[::-1]
        parts.append((p, blend))
    score = up.sleep_propensity.assess
    direct, _ = score(y[targets], g[targets], single, ("density",))
    mixed, ok = score(y, g, parts, ("density", "shared"))
    assert mixed["shared"] == prior["full"]["joint"]
    return dict(
        settings=settings,
        panels=up.PANELS,
        n=len(targets),
        order=["mean", "lower", "upper"],
        correct_shared_density=counts,
        direct=direct,
        blend=mixed,
        advance=bool(ok and all(direct["density"][k][0] > 0 for k in ("net", "log_gain"))),
        limits="Same development outcomes across splits. The spacing was motivated by the visible price and deck distributions.",
    )


def run():
    x, y, g, ids, base = d.sq.age_transfer.inputs()
    rows, _, arrays, _ = d.j.design(x, g)
    fields = [sorted_fields(bank, arrays) for bank in d.layouts(x, g, rows)]
    assert x.HomePlanet.iloc[rows].notna().all()
    # Only U and Q enter the masked-deck pipeline. Check them again with the decks removed.
    blind = x.copy()
    blind.loc[rows, "Deck"] = None
    alt, b = d.ps.design(blind, g)
    up.equal(alt, rows)
    for z, v in zip(arrays[2:], b[2:], strict=True):
        up.equal(z, v)
    orders, idx = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(orders)) % 4)[idx]
    scores = {
        h: evaluate(g[rows], bank, fold[rows]) for h, bank in zip(("Earth", "Mars"), fields, strict=True)
    }

    def total(name, metric):
        return sum(a[name][metric] for a in scores.values())

    good = all(total("density", metric) > total("shared", metric) for metric in ("ll", "correct"))
    print("Follow-up", good)
    report = dict(protocol="70aaa576", seed=SEED, masked=scores, advance_to_transport=good)
    if good:
        report["transport"] = transport(x, y, g, ids, base, rows, arrays, fields)
    (REPORT / "deck_spacing.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
