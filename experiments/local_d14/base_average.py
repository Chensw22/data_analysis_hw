"""Isolate the effect of averaging global, regional and Earth payer base predictions."""

import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    booking3,
    booking3_eval,
    calibration_average,
    cryosleep,
    europa_position,
    extra_transfer,
    late_transfer,
    peer_sleep,
)
from experiments.local_d14.roster_contrasts import odds, profiles, REPORT

ARMS = ("global_pair", "regional", "payer", "all")


def stages(key, x, y, g, ids, paid):
    f, raw, s, refs = extra_transfer.source(key, x, y, g, ids)
    z, coeff = booking3_eval.stages(x, y, g, ids, f, *raw)
    np.testing.assert_allclose(z["payer_age"], s[0], atol=1e-10, rtol=0)
    np.testing.assert_allclose(z["ranked"], refs["ranked"], atol=1e-10, rtol=0)
    rows, _, _, fields = peer_sleep.design(x, g)
    use = np.zeros(len(g), bool)
    use[rows] = np.isin(2 * (fields[rows, 0] - 2) + fields[rows, 3], peer_sleep.PAIR)
    peer = np.array([u["sleeper"] for u in coeff])[f] * use[: len(y)]
    v = z["mars"]
    np.testing.assert_allclose(expit(odds(v) + peer * 4 * v * (1 - v)), z["peer_sleep"], atol=1e-10, rtol=0)
    inputs = np.array([raw[0], raw[1], np.where(paid, raw[2], 0)])
    assert np.isfinite(inputs).all()
    return (
        inputs,
        np.stack((odds(v) - odds(z["ranked"]), peer, odds(s[-1]) - odds(z["peer_sleep"]))),
        s[-1],
        len(coeff),
    )


def score(raw, deltas, p, paid, fixed):
    global_pair, regional, earth = raw
    small, peer, tail = deltas
    pair = (global_pair + regional) / 2
    start = np.where(paid, (earth + pair) / 2, pair)
    v = expit(odds(start) + small)
    out = expit(odds(v) + peer * 4 * v * (1 - v) + tail)
    return np.where(fixed, p, out)


def study(g, y, raw, deltas, p, paid, fixed):
    # Each component model has excluded the same passenger's entire booking.
    mean = raw.mean(1, keepdims=True)
    pred = []
    for j in range(len(ARMS)):
        mix = np.where(((np.arange(3) == j) | (j == 3))[:, None, None], mean, raw)
        pred.append(score(mix, deltas, p, paid, fixed))
    stats = calibration_average.uncertainty(g, y, p, pred)
    out = {}
    for name, a, (net, gain) in zip(ARMS, pred, stats, strict=True):
        change = ((a >= 0.5) == y).astype(int) - ((p >= 0.5) == y)
        out[name] = dict(
            net=net.tolist(),
            log_gain=gain.tolist(),
            nets=change.sum(1).tolist(),
            correct=((a >= 0.5) == y).sum(1).tolist(),
        )
        print(name, net, gain, change.sum(1), flush=True)
    return out


def size_check(y, g, ids, raw, deltas, p, k, paid, fixed):
    mask = np.array(k) == 4
    smaller = raw[:, ~mask].mean(1, keepdims=True)
    base = raw[:, mask]
    bigger = p[mask]
    tags = np.array(late_transfer.PANELS)[mask].tolist()
    folds = [late_transfer.inputs(tag, ids, g, len(y))[0] for tag in tags]
    out = {}
    for j, arm in enumerate(ARMS):
        override = ((np.arange(3) == j) | (j == 3))[:, None, None]
        for label, proposal in [(arm, smaller), (arm + "_half", 0.5 * (smaller + base))]:
            mix = np.where(override, proposal, base)
            a = score(mix, deltas[:, mask], bigger, paid, fixed)
            out[label] = {}
            for key, f, ref, v in zip(tags, folds, bigger, a, strict=True):
                row = booking3_eval.summary(y, g[: len(y)], f, ref, v)
                out[label][key] = {
                    u: row[u] for u in ("fixed", "harmed", "net", "by_fold", "log_gain", "correct")
                } | dict(interval=row["orders"]["interval"])
            print(label, [(r["net"], r["log_gain"]) for r in out[label].values()], flush=True)
    return dict(
        protocol="9dc21ee6",
        results=out,
        advance=all(row[m] > 0 for row in out["all"].values() for m in ("net", "log_gain")),
    )


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    paid = cell[:n] < 2
    fixed = (cryosleep.groups(x, g)[0] | europa_position.design(x, g)[1])[:n]
    rows = []
    for key in late_transfer.PANELS:
        rows.append(stages(key, x, y, g, ids, paid))
        print(key, rows[-1][-1], flush=True)
    raw, deltas, p, k = zip(*rows, strict=True)
    raw = np.stack(raw, axis=1)
    deltas = np.stack(deltas, axis=1)
    p = np.stack(p)
    control = score(raw, deltas, p, paid, fixed)
    np.testing.assert_allclose(control, p, atol=1e-10, rtol=0)
    np.testing.assert_array_equal(control >= 0.5, p >= 0.5)
    results = {}
    for name, mask in [
        ("all", np.ones(len(k), bool)),
        ("four", np.array(k) == 4),
        ("three", np.array(k) == 3),
    ]:
        print(name, flush=True)
        results[name] = study(g[:n], y, raw[:, mask], deltas[:, mask], p[mask], paid, fixed)
    result = dict(
        size_check=size_check(y, g, ids, raw, deltas, p, k, paid, fixed),
        protocol="4ad5744c",
        panels=late_transfer.PANELS,
        stats=["average", "lower", "upper"],
        max_error=float(abs(control - p).max()),
        fixed_rows=int(fixed.sum()),
        results=results,
        limits="Order bootstrap at fixed predictions using reused development outcomes. Six fits per rider all exclude the rider's order, but not necessarily the same other orders.",
    )
    (REPORT / "base_average.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
