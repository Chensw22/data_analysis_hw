"""Recheck the earlier unanimous price vote beyond its original 0.60 cutoff."""

import numpy as np
import json
from threadpoolctl import threadpool_limits
from experiments.local_d14 import four_boundary as b
from experiments.local_d14.four_boundary import up, m
from online_iteration_d16 import cache, recipes, REPORT


def masks(base, root, raw, paid, expert):
    ok = (base < 0.5) & (root < 0.5)
    strict = ok & (raw[:2] < 0.5).all(0) & (paid < 0.5)
    anchor = strict & (expert >= 0.6).all(0)
    low = expert.min(0)
    avg = expert.mean(0)
    return np.stack(
        [
            anchor,
            strict & (low >= 0.5),
            strict & (low >= 0.55),
            ok & (low >= 0.6),
            ok & (low >= 0.5),
            ok & (low >= 0.5) & (avg >= 0.6),
            strict & ((expert >= 0.6).sum(0) >= 3) & (avg >= 0.6),
            ok & (low >= 0.55),
        ]
    ) & ~np.vstack([np.zeros_like(anchor), np.tile(anchor, (7, 1))])


def history(eta, raw, stages, inner, pair, joint, pooled, cell, j):
    blend = (raw[0] + raw[1]) / 2
    paid = np.where(cell < 2, (blend + raw[2]) / 2, blend)
    a = []
    for v in (False, True):
        root = m.same_vote.reference(eta, v)
        p = up.extra.decisions(np.zeros(len(eta), int), stages, inner, root)[0]
        a.append(masks(p[j], root[j], raw[:, j], paid[j], np.vstack([pair, joint, pooled])))
    return np.stack(a)


def run():
    names = ["anchor", "s50", "s55", "any60", "any50", "avg60", "three", "any55"]
    x, y, g, ids = up.booking3.load_manifest()
    predict, reg, valid, _ = m.u.setup(x, y, g, ids)
    panels = []
    for key in up.PANELS:
        i, p, use, out, s = b.panel(key, x, y, g, ids, predict, reg, valid)
        (_, root), raw, paid, _ = m.labels(up.source(key, x, y, g, ids)[1], i)
        flags = masks(p[i], root, raw, paid, s)
        up.equal(flags[0], use[4])
        panels.append(flags)
        print(key, flags @ (2 * y[i].astype(int) - 1), flush=True)
    result, people, _ = m.history_parts(x, y, g, ids, predict, valid, history)
    gains = np.concatenate(result, axis=-1) * (2 * y[np.concatenate(people)].astype(int) - 1)
    hist = np.stack([gains.min(0).sum(1), gains.max(0).sum(1)]).T
    flags = np.stack(panels)
    _, _, choices = recipes()
    live = choices["bill_fare"][0]
    t = np.load("artifacts/proposal_d14_four_vote/prediction_packet.npz")
    j = t["rows"]
    old = t["checks"]
    predicted = (
        masks(t["parent"][j], old[0], old[1:3], old[3], t["scores"])
        & (live[j] < 0.5)
        & ~cache("upper_bound")["reserved"][j]
    )
    evidence = {}
    for u, name in enumerate(names):
        sel = flags[:, u]
        evidence[name] = dict(
            net=(sel @ (2 * y[i].astype(int) - 1)).tolist(),
            fixed=int((sel.any(0) & (y[i] == 1)).sum()),
            harmed=int((sel.any(0) & (y[i] == 0)).sum()),
            bounds=hist[u].tolist(),
            additional=int(predicted[u].sum()),
        )
    print(evidence)
    (REPORT / "vote_audit.json").write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
