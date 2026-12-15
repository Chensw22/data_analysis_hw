"""Compare the 88 incremental party edits after excluding the Mars group-rate replacement."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import cryosleep as cr, trappist
from experiments.local_d15 import relative_party as rp
from experiments.local_d15.relative_party import ev, equal, rv, me

PROTOCOL = "c9677052"
RULES = ("personal", "zero_cut", "without_pool", "movement")


def audit(args, checks):
    x, y, g, ids = args
    n = len(y)
    target, source, code = cr.groups(x, g)
    q = np.arange(n, len(g))
    pooled = cr.estimate((target, source, code), np.arange(n), q, y, g)
    rates = []
    for j in range(4):
        a, b = [y[(code[:n] == j) & m[:n]] for m in (source, target)]
        rates.append((b.sum() + 20 * (a.sum() + 1) / (len(a) + 2)) / (len(b) + 20))
    np.testing.assert_allclose(pooled, np.asarray(rates)[code[q]], rtol=0, atol=1e-12)
    _, p, _, prop, match = checks["test"]
    old = target[q]
    with np.load(ev.fr.CACHE) as z:
        equal(z["ids"], ids[q])
        early = z["payer_age"]
        after = z["trappist"]
    moved = abs(after - early) > 1e-12
    equal(moved[old], trappist.design(x, g)[1][q][old])
    hit = old & match
    np.testing.assert_allclose(early[hit], pooled[hit], rtol=0, atol=1e-12)
    np.testing.assert_allclose(after[hit], p[hit], rtol=0, atol=1e-12)
    print("pool", rates, old.sum(), hit.sum(), moved[hit].sum(), flush=True)
    return target, dict(
        rates=rates,
        training=int(target[:n].sum()),
        test=int(old.sum()),
        proposed=int((old & prop).sum()),
        matched=int(hit.sum()),
        adjusted=int(moved[hit].sum()),
    )


def criteria(r, p, pool):
    aligned = np.where(p >= 0.5, p - r, r - p)
    return np.stack([~pool & (aligned > 1e-12), ~pool & (aligned > 0), ~pool, aligned > 0])


def attribution(bundle, cols, stats):
    args, cell, _, checks, _ = bundle
    _, y, g, _ = args
    n = len(y)
    _, p, _, prop, match = checks["test"]
    code = 2 * cell[n:] + (p >= 0.5)

    def count(bins, sub):
        return np.bincount(bins[sub], minlength=12)

    result = {}
    for a, name in enumerate(RULES):
        take = cols["test"][a]
        proposed = count(code, take & prop)
        chosen = count(code, take & match)
        details = {}
        for label in rp.PANELS:
            _, p, _, scope, _ = checks[label]
            active = scope & cols[label][a]
            bins = 2 * cell[:n] + (p >= 0.5)
            good = (p >= 0.5) == y
            fix = count(bins, active & good)
            loss = count(bins, active & ~good)
            same = fix / np.maximum(1, fix + loss)
            ordinary = (2 * same - 1) * chosen
            low = 2 * np.maximum(0, proposed * same - (proposed - chosen)) - chosen
            delta = active * np.where(good, 1, -1)
            net = np.bincount(g[:n], weights=delta)
            equal([fix.sum(), loss.sum()], [stats[name][label][k] for k in ("fixed", "harmed")])
            np.testing.assert_allclose(
                low.sum(), stats[name][label]["direction"]["fixed"]["mean"], atol=5.1e-5, rtol=0
            )
            details[label] = dict(
                same_rate=round(float(ordinary.sum()), 4),
                conservative=round(float(low.sum()), 4),
                without_best_order=int(net.sum() - net.max()),
                cells=np.c_[fix, loss, proposed, chosen, ordinary, low].round(4).tolist(),
            )
        result[name] = details
    return result


def run():
    bundle = rp.inputs()
    args, _, live, checks, _ = bundle
    n = len(args[1])
    pool, summary = audit(args, checks)
    cols = {k: criteria(r, p, pool[n:] if k == "test" else pool[:n]) for k, (r, p, *_) in checks.items()}
    stats = rp.compare(bundle, cols, RULES)
    assert stats["movement"] == rv.report("relative_party")["stats"]["movement"]
    detail = attribution(bundle, cols, stats)
    main = stats["personal"]
    packet = rp.save(bundle, cols["test"][0], main["passed"], PROTOCOL, "personal_party.csv")
    out = dict(
        protocol=PROTOCOL,
        source=rp.PROTOCOL,
        pooled=summary,
        stats=stats,
        removed=88 - main["changes"],
        columns=["repaired", "harmed", "proposed", "retained", "same_rate_net", "conservative_net"],
        by_direction=detail,
        packet=packet,
        advance=packet["saved"],
        limits="The proposed scope follows inspected results. Hypothetical equal rates for matched and excluded edits serve as sensitivity analysis only. The transfer of correction rates is unverified.",
    )
    (me.REPORT / "personal_party.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
