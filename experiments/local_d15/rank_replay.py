"""Replay reversals supported by both same-price estimates against historical votes."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import shared_rank as sr, track_replay as tr
from experiments.local_d15.track_replay import cv, lin, mt

PROTOCOL = "1b66f498"
NAMES = ("agree", "pairs", "mixture", "triple", "up", "down", "track")


def changed(pay, arrays, material, table, t, q, g, labels):
    assert not np.intersect1d(g[t], g[q]).size and len(t) == len(labels)
    a = np.flatnonzero(np.isin(pay, t))
    b = np.flatnonzero(np.isin(pay, q))
    ix = np.searchsorted(t, pay[a])
    cv.equal(t[ix], pay[a])
    # The most similar donor per order was preselected using only visible fields.
    cv.equal(np.isin(pay, t), np.isin(g[pay], g[t]))
    theta = np.concatenate(lin.coefficients(a, mt.tp.EMPTY, arrays, labels[ix], mt.tp.EMPTY, "separate"))
    track, _ = mt.compare(theta, material, a, labels[ix], b)
    local, _ = sr.compare(theta, (*material[:3], table), a, labels[ix], b)
    np.testing.assert_allclose(track[0], local[0], atol=1e-12, rtol=0)
    target = local[0] < 0.5
    pairs = (local[1 + sr.NAMES.index("pairs")] >= 0.5) == target
    mixture = (local[1] >= 0.5) == target
    reference = (track[1] >= 0.5) == target
    both = pairs & mixture
    return (
        pay[b],
        target,
        np.stack([both, pairs, mixture, both & reference, both & target, both & ~target, reference]),
    )


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    context = pay, arrays, mt.tp.context(g, pay, arrays), sr.edges(x, g, pay)
    history = tr.replay(args, context, changed, NAMES)
    test = tr.coverage(args, context, changed, NAMES)
    prior = json.loads((cv.REPORT / "track_replay.json").read_text())
    assert prior["protocol"] == tr.PROTOCOL and prior["matched"] == mt.PROTOCOL
    assert test["track"] == prior["test"]["full"]
    # The multinomial bootstrap combines rows with identical contrast vectors.
    for key, value in history["track"].items():
        if not key.endswith("_ci"):
            assert prior["historical"]["full"][key] == value
    main = history["agree"]
    passed = main["order_ci"][0] > 0 and main["price_ci"][0] > 0 and test["agree"]["remaining"] > 0
    report = dict(
        protocol=PROTOCOL,
        rank_protocol=sr.PROTOCOL,
        matched=mt.PROTOCOL,
        incumbent=prior["incumbent"],
        train=3191,
        uncovered=9,
        eligible_test=1598,
        historical=history,
        test=test,
        advance=bool(passed),
        limits="Development labels overlap with discovery. Test checks use only visible data and previous decisions.",
    )
    (cv.REPORT / "rank_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
