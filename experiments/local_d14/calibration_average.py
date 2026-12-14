"""Hold each trained base fixed and average repeated calibration predictions across training subsets."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import booking3, booking3_eval, extra_transfer, late_transfer, europa_position
from experiments.local_d14.roster_contrasts import CACHE, REPORT, odds

ARMS = ("half", "only", "late", "random", "blocked")


def predictions(stages, inner):
    p = stages[-1]
    final = inner[:, -1]
    refit = final.mean(0)
    delta = odds(final) - odds(inner[:, -2])
    late = expit(odds(stages[-2]) + 0.5 * ((odds(p) - odds(stages[-2])) + delta.mean(0)))
    return np.stack(
        [0.5 * (p + refit), refit, late, 0.5 * (p + final[:3].mean(0)), 0.5 * (p + final[3:].mean(0))]
    )


def read(key, y, g, ids):
    n = len(y)
    test = key == "test"
    q = ids[n:] if test else ids[:n]
    if test:
        fold = np.zeros(len(q), int)
        values = []
        for name in extra_transfer.STAGES:
            with np.load(CACHE / (name + ".npz")) as z:
                np.testing.assert_array_equal(z["ids"], ids)
                values.append(z["aligned"][n:])
        stages = np.stack(values)
        assert not np.intersect1d(g[:n], g[n:]).size
    else:
        fold, p, refs = late_transfer.inputs(key, ids, g, n)
        stages = np.stack((refs["payer_age"], refs["before"], p))
        for h in np.unique(fold):
            assert not np.intersect1d(g[:n][fold == h], g[:n][fold != h]).size
    with np.load(extra_transfer.ROOT / (key + ".npz")) as z:
        np.testing.assert_array_equal(z["ids"], q)
        np.testing.assert_array_equal(z["fold"], fold)
        inner = z["pred"]
        assert inner.shape == (6, 3, len(q)) and ((inner > 0) & (inner < 1)).all()
    return fold, stages[-1], predictions(stages, inner)


def uncertainty(g, y, base, arms):
    # Average over splits first, keeping all passengers and repeats for each sampled order.
    def hit(p):
        return ((p >= 0.5) == y).astype(float)

    def ll(p):
        return np.log(np.where(y, p, 1 - p))

    _, idx = np.unique(g, return_inverse=True)
    matrix = np.array(
        [np.bincount(idx, weights=(fn(a) - fn(base)).mean(0)) for a in arms for fn in (hit, ll)]
    ).T
    rng = np.random.default_rng(20270127)
    draws = []
    for _ in range(100):
        picks = rng.integers(0, len(matrix), size=(100, len(matrix)))
        w = np.bincount((picks + len(matrix) * np.arange(100)[:, None]).ravel(), minlength=len(matrix) * 100)
        draws.append(w.reshape(100, -1) @ matrix)
    bounds = np.quantile(np.vstack(draws), [0.025, 0.975], axis=0)
    return np.column_stack([matrix.sum(0), bounds.T]).reshape(len(arms), 2, 3).round(3)


def crossed(ids, y, g, overridden=None):
    before = []
    actual = []
    sizes = []
    for key in late_transfer.PANELS:
        f, p, r = late_transfer.inputs(key, ids, g, len(y))
        before.append(r["before"] if overridden is None else np.where(overridden, 0.5, r["payer_age"]))
        actual.append(p)
        sizes.append(len(np.unique(f)))
    base = np.stack(actual)
    a = odds(np.stack(before))
    d = odds(base) - a
    candidates = expit(a[:, None] + d[None, :])
    index = np.arange(len(actual))
    np.testing.assert_allclose(candidates[index, index], base, atol=1.0e-12, rtol=0)
    out = {}
    for k, mask in [
        ("all", np.ones(len(index), bool)),
        ("four", np.array(sizes) == 4),
        ("three", np.array(sizes) == 3),
    ]:
        scores = base[mask]
        mix = candidates[mask][:, mask]
        opts = dict(
            fixed_early=mix.mean(1),
            fixed_late=mix.mean(0),
            all_pairs=np.broadcast_to(mix.mean((0, 1)), scores.shape),
            original_pairs=np.broadcast_to(scores.mean(0), scores.shape),
        )
        stats = uncertainty(g[: len(y)], y, scores, list(opts.values()))
        out[k] = {
            name: dict(net=hit.tolist(), log_gain=gain.tolist(), correct=((pred >= 0.5) == y).sum(1).tolist())
            for (name, pred), (hit, gain) in zip(opts.items(), stats, strict=True)
        }
        print(k, [(n, v["net"], v["log_gain"]) for n, v in out[k].items()], flush=True)
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    overridden = europa_position.design(x, g)[1][: len(y)]
    panels = {}
    probs = []
    values = []
    for key in late_transfer.PANELS:
        f, p, v = read(key, y, g, ids)
        probs.append(p)
        values.append(v)
        records = panels[key] = {}
        for arm, a in zip(ARMS, v, strict=True):
            row = booking3_eval.summary(y, g[: len(y)], f, p, a)
            records[arm] = {k: row[k] for k in ("net", "log_gain", "by_fold", "fixed", "harmed", "correct")}
        print(key, [(s["net"], s["log_gain"]) for s in records.values()], flush=True)
    base = np.stack(probs)
    all_models = base.mean(0)
    _, raw, test = read("test", y, g, ids)
    summary = uncertainty(g[: len(y)], y, base, np.stack(values, axis=1))
    report = dict(
        protocol="79dd3ebb",
        diagnostic_protocol="97cea320",
        crossed=crossed(ids, y, g),
        earlier_protocol="ebd215a0",
        overridden=int(overridden.sum()),
        payer_age=crossed(ids, y, g, overridden),
        panels=panels,
        mean_single=float(((base >= 0.5) == y).sum(1).mean()),
        average_full=int(((all_models >= 0.5) == y).sum()),
        joint_order=["average", "lower", "upper"],
        joint={
            name: dict(net=a.tolist(), log_gain=b.tolist())
            for name, (a, b) in zip(ARMS, summary, strict=True)
        },
        changes_vs_full={
            name: int(np.sum((a >= 0.5) != (raw >= 0.5))) for name, a in zip(ARMS, test, strict=True)
        },
        limits="Only refits of calibration are compared for test. Full model average is a descriptive figure from reused booking-held predictions.",
    )
    print(report["joint"], report["changes_vs_full"])
    (REPORT / "calibration_average.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
