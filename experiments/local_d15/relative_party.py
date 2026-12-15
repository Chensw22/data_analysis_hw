"""Compare both sides of a contested vote using held-order probabilities."""

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import remaining_vote as rv, confident_party as cp
from experiments.local_d15.remaining_vote import inc, ev, sv, equal, me

PROTOCOL = "83996111"
RULES = ("relative", "half_odds", "ranked", "movement", "all")
PANELS = ("historical", "3", "6", "12")


def details(eta, v, stages, inner):
    p = sv.reference(eta, v)
    raw = ev.et.decisions(np.zeros(len(v), int), stages, inner, p)[0]
    equal(raw >= 0.5, ev.decision(eta, v, stages, inner))
    return np.stack([raw, p, eta, v.astype(float)])


def inputs(source=None):
    args, cell, live, panels, flags, sha = inc.inputs() if source is None else source
    _, y, g, ids = args
    n = len(y)
    name, real, base, proxy, locked, first, last = live
    _, _, _, blocked, reserve, _ = flags
    previous = rv.report("remaining_vote")
    assert previous["sources"] == sha
    scores = np.full((4, len(g)), np.nan)

    def collect(full, lengths, eta, v, stages, inner):
        assert np.isnan(scores[:, full]).all()
        start = 0
        for end in lengths:
            if end > start:
                z = details(eta[:end], v[:end], stages[:, :end], inner[:, :, :end])
                scores[:, full[start:end]] = z[:, start:]
            start = end

    hist, record = rv.recover(args, cell, *flags[:3], observe=collect)
    assert record == previous["folds"]
    equal(scores[0, :n] >= 0.5, hist[0])
    scores[:, n:] = ev.test_reference(args, cell, False, decide=details)[2]
    assert np.isfinite(scores).all()
    equal(scores[0, n:] >= 0.5, proxy)
    prop, match, _, _ = inc.roster(args, cell, live, reserve, proxy)
    equal([prop.sum(), match.sum()], [112, 88])
    for key, filename, goal in (
        ("extended_full", "original", base),
        ("party_increment", "candidate", np.where(match, last, base)),
    ):
        path = ev.ROOT / rv.report(key)["packet"]["file"]
        assert me.sha(path) == previous[filename + "_sha256"]
        data = pd.read_csv(path)
        equal(data.PassengerId, name)
        equal(data.Transported, goal)
    with np.load(inc.om.OUT / "combined.npz") as z:
        equal(z["ids"], ids[:n])
        forecast = {"historical": (z["ranked"], z["combined"])}
    final = inc.sc.inputs(y, g, ids)[1]
    for key, folder, p in zip(
        PANELS[1:],
        (inc.sc.cv.b.output_dir(False, False, seed=inc.sc.cv.SEED), inc.sc.cv.OUT, inc.sc.tw.OUT),
        final,
        strict=True,
    ):
        with np.load(folder / "replay.npz") as z:
            equal(z["ids"], ids[:n])
            forecast[key] = z["ranked"], p
    with np.load(ev.fr.CACHE) as z:
        equal(z["ids"], name)
        forecast["test"] = z["ranked"], z["combined"]
    checks = {}
    for key, (r, p) in forecast.items():
        if key == "test":
            equal(r >= 0.5, first)
            equal(p >= 0.5, last)
            checks[key] = (r, p, scores[:, n:], prop, match)
        else:
            fold, a, b = panels[key]
            equal(r >= 0.5, a)
            equal(p >= 0.5, b)
            scope = inc.scope(np.bincount(g)[g[:n]] > 1, cell[:n], a, b, hist[0], blocked)
            checks[key] = (r, p, scores[:, :n], scope, fold)
    return args, cell, live, checks, previous


def masks(r, p, s):
    ref = s[0]
    opp = (ref >= 0.5) != (p >= 0.5)
    relative = abs(p - 0.5) > abs(ref - 0.5)
    total = p + ref
    pooled = np.where(p >= 0.5, total > 1, total < 1)
    equal(pooled[opp], relative[opp])
    return np.stack(
        [
            relative,
            abs(logit(p)) > abs(logit(ref)) / 2,
            (p >= 0.5) == (r >= 0.5),
            (p - r) * np.sign(p - 0.5) > 0,
            np.ones(len(p), bool),
        ]
    )


def compare(bundle, columns, methods, panels=PANELS):
    args, cell, live, checks, previous = bundle
    _, y, g, ids = args
    n = len(y)
    name, real, base, proxy, locked, first, last = live
    _, _, _, prop, match = checks["test"]
    tags = cell[n:] * 2 + last
    output = {}
    for a, key in enumerate(methods):
        m = columns["test"][a]
        keep = m & match
        who = g[n:][keep]
        table = np.column_stack([np.bincount(tags[z], minlength=12) for z in (m & prop, keep)])
        if key == "all":
            equal(table, np.array(previous["stats"]["historical"]["direction"]["cells"])[:, 2:])
        result = dict(
            proxy=int((m & prop).sum()),
            changes=len(who),
            orders=len(np.unique(who)),
            up=int((keep & last).sum()),
        )
        ok = len(who) > 0
        rng = np.random.default_rng(cp.pr.SEED)
        for label in panels:
            _, p, _, scope, f = checks[label]
            select = scope & columns[label][a]
            idx = np.flatnonzero(select)
            right = (p >= 0.5) == y
            correct = int(right[select].sum())
            delta = np.where(right, 1, -1) * select
            by_fold = np.bincount(f, weights=delta).astype(int).tolist()
            equal(sum(by_fold), 2 * correct - len(idx))
            flags = np.zeros((n, 24), int)
            bins = 2 * cell[idx] + (p[idx] >= 0.5)
            flags[idx, 2 * bins + (~right[idx]).astype(int)] = 1
            stats = cp.evaluate(flags, g[:n], who, table, tags[keep], rng) if len(who) else {}
            report = dict(fixed=correct, harmed=len(idx) - correct, net=by_fold, **stats)
            if label == "historical":
                ok &= min(by_fold) >= 0
            if key == "all":
                old = previous["stats"][label]
                equal([correct, len(idx) - correct], [old["fixed"], old["harmed"]])
                equal(by_fold, old["net_by_split"])
                for kind, value in stats.items():
                    assert value["fixed"] == previous["results"][label][kind]["fixed_rates"]["extra"]
            if label != "3":
                for d in stats.values():
                    ok &= d["unsupported"] == 0 and min(d[t]["interval"][0] for t in ("booking", "block")) > 0
            result[label] = report
        print(
            key,
            result["proxy"],
            len(who),
            [
                (k, result[k]["net"], result[k].get("direction", {}).get("booking", {}).get("interval"))
                for k in panels
            ],
            flush=True,
        )
        result["passed"] = bool(ok)
        output[key] = result
    return output


def save(bundle, keep, passed, protocol, path):
    args, cell, live, checks, previous = bundle
    name, real, base, _, locked, _, last = live
    mask = checks["test"][4] & keep
    chosen = np.where(mask, last, base)
    equal(chosen[locked], real[locked])
    equal(chosen[base != real], base[base != real])
    equal(chosen != base, mask)
    equal((chosen != real).sum(), 75 + mask.sum())
    return inc.kv.archive(
        name, chosen, passed and 0 < mask.sum() < 88, output=inc.OUT.parent / protocol / path
    )


def run():
    bundle = inputs()
    cols = {key: masks(*d[:3]) for key, d in bundle[3].items()}
    stats = compare(bundle, cols, RULES)
    packet = save(bundle, cols["test"][0], stats["relative"]["passed"], PROTOCOL, "relative_party.csv")
    out = dict(
        protocol=PROTOCOL,
        source=rv.PROTOCOL,
        seed=cp.pr.SEED,
        draws=cp.rs.DRAWS,
        repeats=cp.pr.REPEATS,
        stats=stats,
        packet=packet,
        advance=packet["saved"],
        limits="Nonhistorical panels compare different held-order fits for the two probabilities. All panels use the same development passengers. Simulated intervals are conditional on transferred correction rates.",
    )
    (me.REPORT / "relative_party.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
