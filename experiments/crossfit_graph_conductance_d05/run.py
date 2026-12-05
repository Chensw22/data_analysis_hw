"""Discover residual discontinuities on one set of bookings and estimate effects on another."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.run import WIDTHS, graph, curvature, solve, data, odds
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "crossfit_graph_conductance_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("combined", "narrow", "wide", "first_bank_discovery", "second_bank_discovery")


def partition(group, n):
    unique = np.unique(group[:n])
    split = np.random.default_rng(6105).permutation(unique)[: len(unique) // 2]
    first = np.isin(group[:n], split)
    return np.flatnonzero(first), np.flatnonzero(~first)


def run(tag, ids, y):
    t, q, z, _, _, _, _, teacher, source = data(tag, ids, y)
    ix = np.r_[t, q]
    eta = teacher[ix]
    _, g = np.unique(ids[ix].astype("U4"), return_inverse=True)
    left, right, w = graph(z[ix], g)
    a, b = partition(g, len(t))
    role = np.full(len(ix), 2)
    role[a] = 0
    role[b] = 1
    low = np.minimum(role[left], role[right])
    high = np.maximum(role[left], role[right])

    def tier(e):
        return np.digitize(e, np.quantile(e, [0.25, 0.5, 0.75]))

    cells = tier(w) + 4 * tier(abs(eta[left] - eta[right])) + 16 * (3 * high + low)
    perm = np.arange(len(left))
    rng = np.random.default_rng(94212)
    for c in np.unique(cells):
        v = np.flatnonzero(cells == c)
        perm[v] = rng.permutation(v)
    np.testing.assert_array_equal(cells[perm], cells)
    _, inv, cnt = np.unique(g[: len(t)], return_inverse=True, return_counts=True)
    label = np.column_stack([y[t], 1 / cnt[inv]])
    base = [solve(eta, label[obs], obs, left, right, w) for obs in (a, b)]
    result = []
    for j, (disc, est) in enumerate(((a, b), (b, a))):
        readouts = []
        for width in WIDTHS:
            discover = solve(eta, label[disc], disc, left, right, w, width, base[j])
            conduct = curvature(discover[left] - discover[right], width)
            arm = []
            for edge in (conduct, conduct[perm]):
                fitted = solve(eta, label[est], est, left, right, w * edge, start=base[1 - j])
                arm.append(expit(eta[len(t) :] + fitted[len(t) :]))
            readouts.append(arm)
        result.append(readouts)
    path = OUT / f"{tag}.npz"
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        a=t[a],
        b=t[b],
        source=source,
        protocol=sha256(REPORT / "protocol.json"),
        p=result,
        base=[expit(eta[len(t) :] + v[len(t) :]) for v in base[::-1]],
    )
    tmp.replace(path)
    print(tag, len(q), flush=True)


def read(tag, ids, y, t, q):
    actual_t, actual_q, *_, source = data(tag, ids, y)
    np.testing.assert_array_equal(t, actual_t)
    np.testing.assert_array_equal(q, actual_q)
    with np.load(OUT / f"{tag}.npz") as z:
        g = ids[np.r_[t, q]].astype("U4")
        a, b = partition(g, len(t))
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("a", t[a]),
            ("b", t[b]),
            ("source", source),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert not np.isin(g[a], g[b]).any() and not np.isin(g[: len(t)], g[len(t) :]).any()
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        raw = z["p"]
        base = z["base"]
    assert raw.shape == (2, 2, 2, len(q)) and np.all((raw > 0) & (raw < 1))
    logits = odds(raw)
    avg = expit(odds(base).mean(0))
    return np.stack([avg, avg, avg, *base]), expit(
        np.concatenate([logits.mean((0, 1))[None], logits.mean(0), logits.mean(1)])
    )


if __name__ == "__main__":
    ids, y, *_ = load_booking_conformity()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                assess(OUT, REPORT, read, METHODS, "rank_first_crossfit_graph_conductance")
            else:
                run(tag, ids, y)
