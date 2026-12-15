"""Test distinct and overlapping fare-state updates on a replay of the incumbent."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import posterior_fares as pf, rank_replay as rr
from experiments.local_d15.rank_replay import cv, lin, sr, tr

PROTOCOL = "ace24720"
NAMES = ("all", "posterior", "old", "additional", "up", "down", "aligned", "aligned_only")


def changed(pay, arrays, features, edges, bank, t, q, g, labels):
    assert len(t) == len(labels) and not np.intersect1d(g[t], g[q]).size
    a, b = [np.flatnonzero(np.isin(pay, v)) for v in (t, q)]
    ix = np.searchsorted(t, pay[a])
    cv.equal(t[ix], pay[a])
    cv.equal(np.isin(g[pay], g[t]), np.isin(pay, t))
    theta = np.concatenate(lin.coefficients(a, pf.tp.EMPTY, arrays, labels[ix], pf.tp.EMPTY, "separate"))
    local, _ = sr.compare(theta, (*features, edges), a, labels[ix], b)
    price, _ = pf.compare(theta, (*features, bank), a, labels[ix], b)
    np.testing.assert_allclose(local[0], price[0], rtol=0, atol=1e-12)
    target = price[0] < 0.5

    def moves(values, names, key):
        return (values[1 + names.index(key)] >= 0.5) == target

    old = moves(local, sr.NAMES, "pairs") & moves(local, sr.NAMES, "mixture")
    raw = moves(price, pf.NAMES, "original_same")
    aligned = moves(price, pf.NAMES, "aligned")
    together = old & raw
    flags = np.stack(
        [together, raw, old, raw & ~old, together & target, together & ~target, old & aligned, aligned]
    )
    cv.equal(flags[1], flags[0] | flags[3])
    return pay[b], target, flags


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    pay, _, arrays = lin.design(x, g, ids)
    A, _, R, _, Z, V = arrays
    context = pay, arrays, (np.c_[A, R], Z, V), sr.edges(x, g, pay), pf.kernels(x, g, pay)[0]
    history = tr.replay(args, context, changed, NAMES)
    test = tr.coverage(args, context, changed, NAMES)
    prior = json.loads((cv.REPORT / "rank_replay.json").read_text())
    assert prior["protocol"] == rr.PROTOCOL and test["old"] == prior["test"]["agree"]
    for key, value in history["old"].items():
        if not key.endswith("_ci"):
            assert value == prior["historical"]["agree"][key]
    for key in test["all"].keys() - {"orders"}:
        cv.equal(test["posterior"][key], test["all"][key] + test["additional"][key])
    a = history["all"]
    keep = min(a["order_ci"][0], a["price_ci"][0]) > 0 and test["all"]["remaining"] > 0
    report = dict(
        protocol=PROTOCOL,
        prior=rr.PROTOCOL,
        source=pf.PROTOCOL,
        incumbent=prior["incumbent"],
        historical=history,
        train=3191,
        uncovered=9,
        eligible_test=1598,
        test=test,
        advance=bool(keep),
        limits="The three updates reuse multiple inputs. Two possible old votes do not give a fully reconstructed incumbent. The test comparison has no labels.",
    )
    (cv.REPORT / "posterior_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
