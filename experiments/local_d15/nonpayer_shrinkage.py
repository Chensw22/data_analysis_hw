"""Estimate shared shrinkage for nonpayer scores before and after training-only rule selection."""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import reselect_late as late
from experiments.local_d15.linear_location import cv, panels

TERMS = ("child", "sleep", "solo", "party")
V = np.array([0, 1 / 64, 1 / 16, 1 / 4, 1])
ARMS = ("estimated", "penalty4", "penalty64")
METHODS = ("original", "reselected")


def candidates(x, g):
    bank = late.library(x, g)
    group = [bank[n] for n in TERMS]
    assert [len(v.names) for v in group] == [4, 5, 648, 648]
    return group


def update(x, g, ids, cell, groups, t, q, labels, p):
    assert not np.intersect1d(g[t], g[q]).size and labels.shape == p.shape == t.shape
    masked = np.full(len(g), np.nan)
    masked[t] = labels
    d, w = labels - p, p * (1 - p)
    blocks = [("fit", t, q, d, w)]
    *_, cd, cw = late.child_gap.refresh(x, masked, g, ids, cell, blocks)[0]
    layouts = []
    winners = []
    for j, group in enumerate(groups):
        assert group.z.shape[1] == 1
        active = np.isin(t, group.rows)
        features = group.z[:, 0, np.searchsorted(group.rows, t[active])]
        z, s = (cd, cw) if j == 0 else (d, w)
        grad = features @ z[active]
        info = (features**2) @ s[active]
        top = int(np.argmax(grad**2 / (16 + info) - np.log1p(info / 16)))
        winners.append(group.names[top])
        idx = [group.fixed, top]
        rows = np.zeros((2, len(g)))
        rows[:, group.rows] = group.z[idx, 0, :]
        layouts.append((grad[idx], info[idx], rows[:, q]))
    gradient, fisher, Z = (np.stack(v, axis=1) for v in zip(*layouts, strict=True))
    variance = V[:, None, None]
    beta = variance * gradient / (1 + variance * fisher)
    best = (beta * gradient - np.log1p(variance * fisher)).sum(2).argmax(0)
    shift = np.einsum("vkj,kjr->kvr", beta, Z)
    values = np.stack([shift[:, 2], shift[np.arange(2), best], shift[:, 3], shift[:, 1]], axis=1)
    return values, dict(variance=V[best].tolist(), winners=winners)


def run():
    x, y, g, ids, base = cv.at.inputs()
    cell = late.profiles(x, g)[0]
    i = np.flatnonzero(((cell == 4) & x.Deck.eq("G").fillna(False).to_numpy(bool))[: len(y)])
    assert len(i) == 1680
    groups = candidates(x, g)
    parts = [[], []]
    records = {}
    max_diff = 0
    for name, f, final in panels(y, g, ids, base):
        if name == "sixfold":
            with np.load(cv.OUT / "replay.npz") as z:
                cv.equal(f, z["fold"])
                before = z["trappist"]
        else:
            before = cv.up.late_transfer.inputs(name, ids, g, len(y))[2]["before"]
        out = np.full((2, 4, len(y)), np.nan)
        records[name] = []
        key = name if name != "sixfold" else "new"
        for k, (t, q, p) in enumerate(late.signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            shift, entry = update(x, g, ids, cell, groups, t, q, y[t], p)
            out[:, :, q] = expit(logit(before[q]) + shift)
            records[name].append(entry)
        out = out[:, :, i]
        assert np.isfinite(out).all()
        max_diff = max(max_diff, float(np.max(abs(out[0, 0] - final[i]))))
        assert max_diff < 1e-10
        cv.equal(out[0, 0] >= 0.5, final[i] >= 0.5)
        for bucket, (a, *b) in zip(parts, out, strict=True):
            bucket.append((a, np.stack(b)))
        print(
            name, ((out >= 0.5) == y[i]).sum(-1).tolist(), [r["variance"] for r in records[name]], flush=True
        )
    result = {}
    checks = []
    for method, items in zip(METHODS, parts, strict=True):

        def score(part):
            return cv.up.sleep_propensity.assess(y[i], g[i], part, ARMS)[0]

        first, last = score(items[:-1]), score(items[-1:])
        metric = 1 if method == "original" else 0
        checks.extend(
            first["estimated"][m][metric] > 0 and last["estimated"][m][0] > 0 for m in ["net", "log_gain"]
        )
        result[method] = dict(previous=first, sixfold=last)
    report = dict(
        protocol="dab30489",
        rows=len(i),
        terms=TERMS,
        folds=records,
        order=["mean", "lower", "upper"],
        max_reference_error=max_diff,
        metrics=result,
        advance=all(checks),
        limits="Adaptive development on shared labels. The finite reselection library only covers part of the earlier search.",
    )
    (cv.REPORT / "nonpayer_shrinkage.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
