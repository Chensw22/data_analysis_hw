"""Measure joint exposure of two local candidate files to errors shared by a booking."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import party_increment as inc, outcome_risk as risk
from experiments.local_d15.party_increment import rs, ev, me, equal

PROTOCOL = "a5290cf4"
SEED = 20270223
REPEATS = 10


def rates(counts, targets):
    m, c = targets.T
    share = counts[..., 0] / np.maximum(1, counts.sum(-1))
    p = np.maximum(0, m * share - (m - c)) / np.maximum(1, c)
    np.testing.assert_allclose((2 * p - 1) * c, rs.lower(counts, m, c), rtol=0, atol=1.0e-10)
    assert (p >= 0).all() and (p <= 1).all()
    return p


def distribution(p, unit):
    mass = np.ones(1)
    for key in np.unique(unit):
        # The probability of precisely k successes is the gap after the kth largest rate.
        bounds = np.r_[1.0, np.sort(p[unit == key])[::-1], 0.0]
        mass = np.convolve(mass, -np.diff(bounds))
    net = 2 * np.arange(len(mass)) - len(p)
    np.testing.assert_allclose([mass.sum(), mass @ net], [1.0, 2 * p.sum() - len(p)], atol=1.0e-10, rtol=0)
    assert (mass >= 0).all()
    return dict(
        mean=float(round(mass @ net, 4)),
        interval=net[np.searchsorted(mass.cumsum(), [0.025, 0.5, 0.975])].tolist(),
        nonpositive=round(float(mass[net <= 0].sum()), 5),
    )


def simulation(p, unit, bin_id, inc_only, rng, *, include_original=False):
    _, inv = np.unique(unit, return_inverse=True)
    z = p[:, bin_id]
    values = []
    for _ in range(REPEATS):
        u = rng.random((len(p), int(inv.max() + 1)))
        net = 2 * (u[:, inv] < z) - 1
        extra = net[:, inc_only].sum(1)
        all_rows = net.sum(1)
        equal(all_rows - extra, net[:, ~inc_only].sum(1))
        values.append(np.c_[extra, all_rows])
    y = np.vstack(values)
    keys = ["extra", "both"]
    if include_original:
        keys.append("original")
        y = np.c_[y, y[:, 1] - y[:, 0]]
    return {
        key: dict(
            mean=round(float(a.mean()), 4),
            interval=np.quantile(a, [0.025, 0.5, 0.975], method="inverted_cdf").tolist(),
            nonpositive=round(float((a <= 0).mean()), 5),
        )
        for key, a in zip(keys, y.T, strict=True)
    }


def prepare(source=None):
    args, cell, live, panels, flags, hashes = inc.inputs() if source is None else source
    x, y, g, _ = args
    n = len(y)
    prior, _, missing, blocked, reserve, _ = flags
    name, real, base, proxy, _, _, last = live
    i, _, _, _, strict, _, _ = ev.held(args, cell, False, decide=risk.strict)
    strict_prior = np.zeros(n, bool)
    strict_prior[i] = strict
    assert not (strict_prior & ~prior).any()
    a, match, _, _ = inc.roster(args, cell, live, reserve, proxy)
    targets = ev.test_reference(args, cell, False, decide=risk.strict)
    _, _, strong, _, earth, first, end = targets
    equal(last, end)
    parent = earth & first & ~last & strong
    equal(parent, earth & first & ~last & proxy)
    equal(parent & real, real != base)
    assert not (a & parent).any()
    packet = json.loads((me.REPORT / "party_increment.json").read_text())
    path = ev.ROOT / packet["packet"]["file"]
    assert me.sha(path) == packet["packet"]["sha256"] and hashes == packet["sources"]
    frame = pd.read_csv(path)
    equal(frame.PassengerId, name)
    equal(frame.Transported, np.where(match, last, base))
    chosen = frame.Transported.to_numpy() != real
    equal(chosen, (parent & real) | match)
    unit = g[n:][chosen]
    extra = match[chosen]
    equal([sum(chosen), sum(extra), len(np.unique(unit)), len(np.unique(unit[extra]))], [163, 88, 143, 81])
    age = x.Age.to_numpy(float)
    solo = np.bincount(g)[g] == 1
    age_bin = (age >= 25).astype(int) + (age >= 45).astype(int)
    sub = age_bin * 4 + 2 * x.CryoSleep.eq("True").fillna(False).to_numpy(int) + solo
    group = np.where(parent, sub[n:], 12 + 2 * cell[n:] + last)
    total = np.stack([np.bincount(group[m], minlength=24) for m in (parent | a, chosen)], axis=1)
    equal(total.sum(0), [194, 163])
    return (
        (y, g[:n], cell[:n], ~solo[:n], prior, missing, blocked, strict_prior, sub[:n]),
        panels,
        packet,
        total,
        unit,
        group[chosen],
        extra,
    )


def indicators(info, panel):
    y, g, cell, party, prior, missing, blocked, strict, sub = info
    _, first, last = panel
    primary = strict & (cell == 4) & first & ~last
    extra = (inc.scope(party, cell, first, last, prior, blocked) & ~missing) | (missing & (last != y))
    assert not (primary & extra).any()
    rows = np.flatnonzero(primary | extra)
    group = np.where(primary, sub, 12 + 2 * cell + last)
    mask = np.zeros((len(y), 48), int)
    mask[rows, 2 * group[rows] + (last[rows] != y[rows]).astype(int)] = 1
    return mask


def evaluate(info, panels, packet, target, unit, bins, extra):
    g = info[1]
    rng = np.random.default_rng(SEED)
    result = {}
    passed = True
    for key, panel in panels.items():
        flags = indicators(info, panel)
        draws = np.vstack(
            [flags.sum(0), rs.samples(flags, g, rng), rs.samples(flags, (g - 1) // 128, rng)]
        ).reshape(-1, 24, 2)
        if key == "historical":
            equal(draws[0, :12].sum(0), [123, 61])
            prev = json.loads((me.REPORT / "outcome_risk.json").read_text())
            equal(np.c_[draws[0, :12], target[:12]], prev["results"]["both_sides"]["rates"]["cells"])
        report = {}
        for name in ("cells", "direction"):
            if name == "cells":
                data = np.concatenate(
                    [draws[:, :12], draws[:, 12:].reshape(len(draws), 6, 2, 2).sum(2)], axis=1
                )
                targets = np.vstack([target[:12], target[12:].reshape(6, 2, 2).sum(1)])
                group = np.where(extra, 12 + (bins - 12) // 2, bins)
            else:
                data, targets, group = draws, target, bins
            equal(np.c_[data[0, 12:], targets[12:]], packet["stats"][key][name]["cells"])
            p = rates(data, targets)
            prob = p[0, group]
            exact = {
                k: distribution(prob[m], unit[m])
                for k, m in (("original", ~extra), ("extra", extra), ("both", np.ones(len(extra), bool)))
            }
            assert abs(exact["extra"]["mean"] - packet["stats"][key][name]["point"]) < 1.0e-4
            estimate = {
                k: simulation(z, unit, group, extra, rng)
                for k, z in zip(("booking", "block"), np.split(p[1:], 2), strict=True)
            }
            report[name] = dict(fixed_rates=exact, **estimate)
            if key != "3":
                passed &= min(v["extra"]["interval"][0] for v in estimate.values()) > 0
            print(key, name, exact["extra"], estimate["booking"], flush=True)
        result[key] = report
    report = dict(
        protocol=PROTOCOL,
        source=packet["packet"]["sha256"],
        seed=SEED,
        draws=rs.DRAWS,
        repeats=REPEATS,
        intervals=[0.025, 0.5, 0.975],
        results=result,
        promote=bool(passed),
        limits="Conditional transfer scenarios. Same-order outcomes use a shared uniform draw after unmatched support is deducted. Adaptive selection and individual test outcomes are unobserved.",
    )
    return report


def run():
    report = evaluate(*prepare())
    (me.REPORT / "party_risk.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
