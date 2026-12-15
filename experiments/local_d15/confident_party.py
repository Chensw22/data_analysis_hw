"""Use a fixed probability floor for the extra booking changes, including uncovered risks."""

import json
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d15 import party_risk as pr
from experiments.local_d15.party_risk import inc, me, rs, equal

PROTOCOL = "9350b6d9"
LEVELS = (60, 55, 50)


def armed(scores, level):
    return np.maximum(scores, 1 - scores) >= level / 100


def evaluate(flags, units, selected, targets, group, rng):
    samples = np.vstack(
        [flags.sum(0), rs.samples(flags, units, rng), rs.samples(flags, (units - 1) // 128, rng)]
    )
    samples = samples.reshape(-1, 12, 2)
    stats = {}
    for name in ("cells", "direction"):
        if name == "cells":
            data = samples.reshape(len(samples), 6, 2, 2).sum(2)
            bins = group // 2
            table = targets.reshape(6, 2, 2).sum(1)
        else:
            data, bins, table = samples, group, targets
        equal(np.bincount(bins, minlength=len(table)), table[:, 1])
        unsupported = int(table[data[0].sum(1) == 0, 1].sum())
        p = pr.rates(data, table)
        fixed = pr.distribution(p[0, bins], selected)
        scenario = {}
        for k, z in zip(("booking", "block"), np.split(p[1:], 2), strict=True):
            scenario[k] = pr.simulation(z, selected, bins, np.ones(len(bins), bool), rng)["extra"]
        stats[name] = dict(unsupported=unsupported, fixed=fixed, **scenario)
    return stats


def run():
    args, cell, live, panels, flags, sha = inc.inputs()
    _, y, g, ids = args
    n = len(y)
    prior, _, missing, blocked, reserve, _ = flags
    name, real, base, proxy, locked, _, final = live
    prop, match, _, _ = inc.roster(args, cell, live, reserve, proxy)
    previous = json.loads((me.REPORT / "party_risk.json").read_text())
    original = json.loads((me.REPORT / "party_increment.json").read_text())
    assert original["sources"] == sha and original["packet"]["sha256"] == previous["source"]
    rng = np.random.default_rng(pr.SEED)
    with np.load(inc.om.OUT / "combined.npz") as z:
        equal(z["ids"], ids[:n])
        probs = {"historical": z["combined"]}
    probs.update(zip(("3", "6", "12"), inc.sc.inputs(y, g, ids)[1], strict=True))
    with np.load(inc.ev.fr.CACHE) as z:
        equal(z["ids"], name)
        active = z["combined"]
    equal(active >= 0.5, final)
    tag = cell[n:] * 2 + final
    multi = np.bincount(g)[g[:n]] > 1
    results = {}
    accepted = True
    proposal = base.copy()
    for cut in LEVELS:
        keep = armed(active, cut)
        selected = match & keep
        if cut == LEVELS[0]:
            proposal[selected] = final[selected]
        target = np.stack([np.bincount(tag[m], minlength=12) for m in (prop & keep, selected)], axis=1)
        groups = tag[selected]
        test = g[n:][selected]
        result = dict(
            proxy=int(target[:, 0].sum()),
            changes=int(selected.sum()),
            orders=len(np.unique(test)),
            up=int((selected & final).sum()),
            down=int((selected & ~final).sum()),
        )
        print(cut, result, flush=True)
        if cut == 50:
            equal(target, np.array(original["stats"]["historical"]["direction"]["cells"])[:, 2:])
        for key, (_, ranked, last) in panels.items():
            equal(probs[key] >= 0.5, last)
            valid = armed(probs[key], cut)
            take = inc.scope(multi, cell[:n], ranked, last, prior, blocked) & ~missing & valid
            cost = missing & (last != y) & valid
            rows = np.flatnonzero(take | cost)
            flags = np.zeros((n, 24), int)
            bins = cell[rows] * 2 + last[rows]
            flags[rows, bins * 2 + (last[rows] != y[rows]).astype(int)] = 1
            stats = evaluate(flags, g[:n], test, target, groups, rng)
            for k, v in stats.items():
                if cut == 50:
                    assert v["fixed"] == previous["results"][key][k]["fixed_rates"]["extra"]
                if cut == LEVELS[0] and key != "3":
                    accepted &= (
                        v["unsupported"] == 0 and min(v[s]["interval"][0] for s in ("booking", "block")) > 0
                    )
            result[key] = dict(
                fixed=int((take & (last == y)).sum()),
                harmed=int((take & (last != y)).sum()),
                uncovered_charge=int(cost.sum()),
                **stats,
            )
            print(
                key,
                stats["direction"]["unsupported"],
                stats["cells"]["booking"]["interval"],
                stats["direction"]["booking"]["interval"],
                flush=True,
            )
        results[cut] = result
    equal(proposal[locked], real[locked])
    equal(proposal[real != base], base[real != base])
    equal(int((proposal != real).sum()), 75 + results[LEVELS[0]]["changes"])
    package = inc.kv.archive(
        name,
        proposal,
        accepted and np.any(proposal != base),
        output=inc.OUT.parent / PROTOCOL / "confident_party.csv",
    )
    report = dict(
        protocol=PROTOCOL,
        source=previous["source"],
        draws=rs.DRAWS,
        repeats=pr.REPEATS,
        seed=pr.SEED,
        results=results,
        packet=package,
        advance=package["saved"],
        limits="Rates transferred from held proxies to the additional roster only. The 75 reference changes stay fixed.",
    )
    (me.REPORT / "confident_party.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
