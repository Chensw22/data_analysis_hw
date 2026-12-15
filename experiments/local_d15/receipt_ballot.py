"""Estimate the effect of restoring receipt transitions and cabin evidence on the old ballot."""

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
import verify_cabin_basket_concordance_n29 as cabin
from experiments.local_d15 import fare_ballot as fb
from experiments.local_d15.fare_ballot import ev, me, kv, equal

PROTOCOL = "2677bf38"
ARMS = ("all", "without_cabin", "without_fare", "fare")
rv = ev.rv


def roster(ids):
    raw = pd.concat(
        [
            pd.read_csv(
                ev.ROOT / "data/official" / f"{s}.csv", usecols=lambda c: c not in ("Name", "Transported")
            )
            for s in ("train", "test")
        ],
        ignore_index=True,
    )
    equal(raw.PassengerId, ids)
    return cabin.contexts(raw)


def placements(ctx, t, q, y):
    sources, bill = ctx
    observed = np.zeros(len(y), bool)
    observed[t] = y[t]
    return np.stack([cabin.predict(x, a, bill, observed, t, q) for x, a in sources], axis=1)


def apply(b, conf, fees, raw, empty):
    scores, values = fees
    margin = np.where(b, conf, -conf)
    move = rv.zero.apply(scores, margin, b, empty, np.ones_like(b))
    zero = b ^ move
    opposed = zero ^ rv.joint.policies(values, zero, conf)[rv.joint.RULE]
    return opposed, opposed ^ cabin.edit(raw, opposed, conf)


def simulate(cell, ctx, context, y, g, ids, previous):
    train, test = previous
    pred = np.tile(np.r_[train, test], (len(ARMS), 1))
    seen = np.zeros(len(ids), bool)
    changes = []
    for k in (-1, 0, 1, 2, 3, 4):
        t, q, m, fare, (eta, stages, inner), fees = context[k]
        assert not seen[q].any() and not np.intersect1d(g[t], g[q]).size
        seen[q] = True
        raw = placements(ctx, t, q, y)
        if k == -1:
            baseline, z = rv.archive(cabin.NAME, ids[q])
            gap = float(np.max(abs(raw - z["scores"])))
            np.testing.assert_allclose(raw, z["scores"], atol=1e-9, rtol=0)
            equal((z["parent"] >= 0.5) ^ cabin.edit(raw, z["parent"] >= 0.5, z["confidence"]), baseline)
            print("Cabin max error", gap, flush=True)
        conf = abs(logit(m.clip(0.003, 0.997)))
        empty = cell[q] >= 4
        receipts, both = apply(fare, conf, fees, raw, empty)
        plain = apply(m >= 0.5, conf, fees, raw, empty)[1]
        held = cell[q] == 4
        for j, v in enumerate((both, receipts, plain, fare)):
            # Preserve the original two-rule vote exactly for Earth nonpayers.
            pred[j, q] = ev.decision(eta, np.where(held, fare, v), stages, inner)
        equal(pred[-1, q], np.r_[train, test][q])
        equal(pred[:, q[held]], np.tile(pred[-1, q[held]], (len(ARMS), 1)))
        changes.append(dict(fold=k, n=len(q), moved=(pred[:, q] != pred[-1, q]).sum(1).tolist()))
        print(changes[-1], flush=True)
    equal(seen.sum(), 8532 + 4277)
    return pred, changes, gap


def run():
    data, context, options = fb.build()
    args, cell, live, panels, missing, guards, sources = data
    _, y, g, ids = args
    n = len(y)
    pred, changes, gap = simulate(cell, roster(ids), context, y, g, ids, options[0])
    initial = json.loads((me.REPORT / "fare_ballot.json").read_text())
    parent = json.loads((me.REPORT / "party_increment.json").read_text())["packet"]
    file = ev.ROOT / parent["file"]
    assert me.sha(file) == parent["sha256"]
    frame = pd.read_csv(file)
    equal(frame.PassengerId, live[0])
    old = frame.Transported.to_numpy() != live[2]
    equal(old.sum(), 88)
    stats = {}
    for i, key in enumerate(ARMS):
        metrics, now = fb.assess(data, pred[i, :n], pred[i, n:])
        if key == "fare":
            assert metrics == initial["variants"]["fare"]
        edited = now != live[2]
        stats[key] = dict(
            held=metrics,
            overlap=int((old & edited).sum()),
            lost=int((old & ~edited).sum()),
            new=int((edited & ~old).sum()),
        )
        if i == 0:
            primary = now
    winner = stats["all"]["held"]
    keep = (
        winner["passed"]
        and winner["roster"]["disagreements"] < stats["fare"]["held"]["roster"]["disagreements"]
    )
    candidate = kv.archive(live[0], primary, keep, output=me.OUT.parent / PROTOCOL / "receipt_party.csv")
    report = dict(
        protocol=PROTOCOL,
        source=fb.PROTOCOL,
        hashes=sources,
        max_error=gap,
        variants=ARMS,
        changed_vs_fare=changes,
        results=stats,
        packet=candidate,
        advance=candidate["saved"],
        limits="The reconstructed classifiers share labels and approximate historical votes. No official test outcomes are used.",
    )
    (me.REPORT / "receipt_ballot.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
