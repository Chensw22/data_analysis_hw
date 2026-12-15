"""Score the incremental and joint effects of the additional physical room assignments."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import masked_transfer as mt, location_replay as lr
from experiments.local_d15.masked_transfer import mask, loc, cv, rb, po

NAMES = ("all_nonpayers", "new_nonpayers", "all", "new", "earlier_nonpayers")


def extended(args):
    x, y, g, ids = args
    _, _, _, codes, report = mt.read(*args)
    assert report["allow_restricted"]
    extra = (codes[0] == "") & (codes[1] != "")
    fixed, exact = loc.po.rn.recover(x, ids)
    cv.equal(exact, codes[0] != "")
    cv.equal(codes[0, exact], codes[1, exact])
    notes = pd.Series(codes[1, extra]).str.split("/", expand=True)
    fixed.loc[extra, "Deck"] = notes[0].to_numpy()
    fixed.loc[extra, "Side"] = notes[2].to_numpy()
    fixed.loc[extra, "CabinNumber"] = notes[1].to_numpy(float)
    X, lookup, old_group, known, old_target, old_w, _ = loc.design(x, g, ids, len(y))
    group = 2 * fixed.Deck.eq("G").fillna(False).to_numpy(int) + (x[loc.po.FEES].sum(axis=1) > 0).to_numpy(
        int
    )
    target = (exact | extra) & fixed.Deck.isin(["F", "G"]).to_numpy()
    cv.equal(target & ~extra, old_target)
    cv.equal(group[~extra], old_group[~extra])
    assert not (known & target).any()
    # All newly resolved rows were originally missing. They never enter any fit.
    cv.equal(known, x.Deck.isin(["F", "G"]).to_numpy())
    bump = np.exp(-0.5 * ((fixed.CabinNumber.fillna(-1).to_numpy(float) - 950) / 150) ** 2)
    w = fixed.Side.eq("S").fillna(False).to_numpy(float) * bump
    cv.equal(old_w[~extra], w[~extra])
    cv.equal(w[target], loc.po.registration(fixed, g)[1][target, 0] / 2)
    return (X, lookup, group, known, target, w, bump), extra, report


def replay(data, extra, y, g, ref, plans, offset=0):
    result, weights = loc.panel(data, y, g, ref, plans, offset)
    new = extra[offset : offset + len(ref)]
    a, b = result[loc.NAMES.index("nonpayer")], result[0]
    out = np.stack([a, np.where(new, a, ref), b, np.where(new, b, ref), np.where(new, ref, a)])
    cv.equal(out[0], np.where(new, out[1], out[4]))
    return out, weights


def formal(ids, ref, out):
    names, p = rb.fr.four_choice.scored()
    cv.equal(ids, names)
    benchmarks = {"59879182": p >= 0.5}
    for key in ("extended_full", "personal_party"):
        meta = rb.report(key)["packet"]
        path = rb.ev.ROOT / meta["file"]
        assert rb.me.sha(path) == meta["sha256"]
        table = pd.read_csv(path)
        cv.equal(ids, table.PassengerId)
        benchmarks[key] = table.Transported.to_numpy(bool)
    flip = (out >= 0.5) != (ref >= 0.5)
    return dict(
        up=(flip & (out >= 0.5)).sum(1).tolist(),
        down=(flip & (out < 0.5)).sum(1).tolist(),
        already={k: (flip & ((out >= 0.5) == v)).sum(1).tolist() for k, v in benchmarks.items()},
    )


def run():
    args, panels, folds, current, _, _, sources = lr.references()
    _, y, g, ids = args
    n = len(y)
    data, extra, r = extended(args)
    old = rb.report("location_replay")
    original = rb.report("integrated_location")
    assert sources == old["sources"] == original["sources"]
    parts = []
    for j, (name, f, base) in enumerate(zip(panels, folds, current, strict=True)):
        splits = ((np.flatnonzero(f != k), np.flatnonzero(f == k)) for k in np.unique(f))
        out, coefs = replay(data, extra, y, g, base, splits)
        cv.equal(coefs, original["coefs"][name])
        cv.equal(((out[-1] >= 0.5) == y).sum(), old["dev"]["after"][j])
        parts.append((base, out))
        print(name, po.paired(y, extra[:n], base, out[0]), flush=True)
    info = loc.ps.evaluate(args, folds, panels, parts, NAMES)
    _, _, f, _ = rb.load(args)
    src = rb.report("route_europa")
    assert src["sha256"] == sources["route_europa"]
    with np.load(rb.ev.ROOT / src["cache"]) as z:
        cv.equal(z["ids"], ids)
        hist, full = z["historical"], z["full"]
    plans = []
    for k, t, q, rest in rb.me.plans(ids[:n]):
        cv.equal(np.flatnonzero(f == k), np.sort(np.r_[q, rest]))
        plans.append((t, np.r_[q, rest]))
    dev, _ = replay(data, extra, y, g, hist, plans)
    historical = {}
    for name, p in zip(NAMES, dev, strict=True):
        historical[name] = dict(
            **po.paired(y, slice(None), hist, p),
            net_by_fold=[po.paired(y, q, hist, p)["net"] for _, q in plans],
        )
    cv.equal(historical["earlier_nonpayers"]["after"], old["historical"]["after"])
    out, coef = replay(data, extra, y, g, full, [(np.arange(n), np.arange(len(full)))], n)
    cv.equal(coef, original["coefs"]["full"])
    official = formal(ids[n:], full, out)
    stats = historical[NAMES[0]]
    info.update(
        protocol=mask.RESTRICTED,
        panels=panels,
        sources=sources,
        methods=NAMES,
        masks=r["sha256"],
        historical=historical,
        formal=official,
        limits="Rules developed on observed registrations. Fresh and historical splits share outcomes. No labels used to reconstruct locations.",
    )
    info["advance"] &= stats["net"] > 0 and stats["log_gain"] > 0 and min(stats["net_by_fold"]) > 0
    print(historical, official, flush=True)
    (cv.REPORT / "cross_deck_replay.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
