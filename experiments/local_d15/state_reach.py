"""Structural limits for changing only price states and for recombining production scores."""

import json
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow
from threadpoolctl import threadpool_limits
from experiments.local_d15 import roster_bound as old, regional_floor as rf

cv, rb, ub = rf.cv, rf.rb, rf.ub
PROTOCOL = "76eddba6"


def extremes(base, rows, scores):
    low, high, _, mix = np.moveaxis(scores, -2, 0)
    rest = base[..., rows] - 0.25 * mix
    assert np.all((rest >= -1e-12) & (rest <= 0.75 + 1e-12))
    sides = np.stack([rest + 0.25 * low, rest + 0.25 * high])
    assert np.all(sides[0] <= base[..., rows] + 1e-12)
    assert np.all(sides[1] >= base[..., rows] - 1e-12)
    return sides


def local(y, panels, rows, data):
    n = len(y)
    out = {}
    for name, p, s in zip(ub.MODELS, panels, data, strict=True):
        floor, ceil = extremes(p, rows, s)
        up = (ceil >= 0.5) & (p[:, rows] < 0.5)
        down = (floor < 0.5) & (p[:, rows] >= 0.5)
        turn = (up & y[rows].astype(bool)) | (down & ~y[rows].astype(bool))
        wrong = (p >= 0.5) != y
        inside = wrong[:, rows].sum(1)
        outside = wrong.sum(1) - inside
        trapped = np.where(y[rows], ceil < 0.5, floor >= 0.5)
        cv.equal(inside - turn.sum(1), trapped.sum(1))
        errors = outside + trapped.sum(1)
        out[name] = dict(
            eligible=len(rows),
            upward=up.sum(1).tolist(),
            downward=down.sum(1).tolist(),
            best_possible_fixes=turn.sum(1).tolist(),
            wrong_outside=outside.tolist(),
            wrong_inside=trapped.sum(1).tolist(),
            max_correct=(n - errors).tolist(),
            still_short=(np.ceil(0.98 * n).astype(int) - n + errors).tolist(),
            always_unreachable=int(trapped.all(0).sum()),
        )
    return out


def verify_flow(prob, best, cell, expected):
    # A unit flow can join a best-negative to a best-positive only if all its scores are smaller.
    visible = np.isfinite(prob)
    flip = ((prob >= 0.5) != best[:, None]) & visible
    ix = np.flatnonzero(flip.any(1))
    a = ix[~best[ix]]
    b = ix[best[ix]]
    compatible = (cell[a, None] == cell[b]) & (visible[a, None, :] == visible[b]).all(2)
    p = np.nan_to_num(prob)
    i, j = np.where(compatible & (p[a, None, :] <= p[b]).all(2))
    first = len(a)
    last = first + len(b)
    source = np.r_[np.full(first, last), i, first + np.arange(len(b))]
    sink = np.r_[np.arange(first), first + j, np.full(len(b), last + 1)]
    graph = csr_matrix((np.ones(len(source), int), (source, sink)), shape=(last + 2, last + 2))
    flow = maximum_flow(graph, last, last + 1).flow_value
    cv.equal(
        [len(ix), len(i), flow, len(ix) - flow],
        [expected[k] for k in ("disagree", "edges", "disjoint_pairs", "change_cap")],
    )


def formal(ids, cell, rows, refs, data, best):
    board = json.loads(old.read("rank_first/official.json"))
    prior = rb.report("roster_bound")
    assert board["best_ref"] == prior["reference"]
    count = old.matches(board["best_public_score"])
    needed = {
        str(r["rank"]): old.matches(r["score"]) - count for r in board["leaders"] if r["rank"] in (1, 3)
    }
    assert needed == prior["net_needed_to_tie"]
    assert old.me.sha(old.fr.CACHE) == prior["original_cache"]
    with np.load(old.fr.CACHE) as z:
        cv.equal(z["ids"], ids)
        cv.equal(z["cell"], cell)
        prob = np.column_stack([*(z[k] for k in old.STAGES), *z["bases"][1:], z["price"], z["bill_estimate"]])
    cv.equal(prob.shape, (old.N, 15))
    capped, _, regional, _ = rf.updated(refs, data, rows, cell)
    endpoints = extremes(refs, rows, data)

    def spread(columns):
        full = np.full((len(ids), len(columns)), np.nan)
        full[rows] = columns.T
        return full

    columns = {
        "original": np.empty((len(ids), 0)),
        "new_combinations": np.vstack([refs, capped, regional]).T,
        "quarter_endpoints": spread(endpoints.reshape(-1, len(rows))),
        "independent_bills": spread(data[:, 3]),
        "hypothetical_states": spread(data[:, :2].reshape(-1, len(rows))),
    }
    checks = {}
    bound = 0
    for name, extra in columns.items():
        prob = np.column_stack([prob, extra])
        c = old.count(prob, best, cell)
        verify_flow(prob, best, cell, c)
        if name == "original":
            assert c["change_cap"] == prior["comparison"]["by_availability"]["change_cap"] == 511
        assert c["change_cap"] >= bound
        bound = c["change_cap"]
        c.update(
            columns=prob.shape[1],
            short_of_first=max(0, needed["1"] - bound),
            fixes_if_using_max={k: (bound + v + 1) // 2 if bound >= v else None for k, v in needed.items()},
        )
        print(name, prob.shape, c["disagree"], bound, flush=True)
        checks[name] = c
    return dict(reference=board["best_ref"], observed=board["observed_at"], needed=needed, comparison=checks)


def run():
    x, y, g, ids = cv.b.load_manifest()
    n = len(y)
    digest = rb.report("upper_bound")["sha256"]
    assert rb.me.sha(ub.CACHE) == digest
    with np.load(ub.CACHE) as z:
        cv.equal(ids, z["ids"])
        names = rb.report("upper_bound")["names"]
        region = cv.at.profiles(x, g)[0]
        test = z["rows"] >= n
        cv.equal(z["rows"][~test], z["paid"])
        check, p = rb.fr.four_choice.scored()
        cv.equal(ids[n:], check)
        cv.equal(z["best"], p >= 0.5)
        held = local(y, z["panels"], z["paid"], z["dev"])
        roster = formal(
            ids[n:], region[n:], z["rows"][test] - n, z["base"][:, n:], z["full"][:, :, test], z["best"]
        )
    report = dict(
        protocol=PROTOCOL,
        source=digest,
        panels=names,
        local=held,
        formal=roster,
        limits="Per-person oracle on development orders only. Production bounds count possible changes, not corrections, for monotone combinations preserving unanimous signs, by profile and availability. No test outcomes or individualized answers.",
    )
    print(held["integrated"], flush=True)
    (cv.REPORT / "state_reach.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
