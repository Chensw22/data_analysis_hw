"""Compare cfb4682 on held-out blocks of 128 consecutive order numbers."""

import argparse
import json
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    booking3,
    booking3_eval,
    compact_vote,
    earth_residuals,
    earth_transfer,
    europa_position,
    mars_tariff,
    missing_share,
    repeat_booking,
    trappist,
)
from experiments.local_d14.roster_contrasts import CACHE, REPORT, compare, odds, paired, profiles, signals

DIR = booking3.output_dir(False, False, macro=True)
STAGES = ("mars_tariff", "europa_position", "missing_share", "earth_residuals", "trappist")


def finish(x, y, g, ids, blocks, local, candidates, key):
    """Use the existing estimators and the same training-order residuals for every stage."""
    n = len(y)

    def delta(parts):
        return parts[0][key]

    tariff = mars_tariff.fit(mars_tariff.inputs(x, g), g, blocks, n)[0]
    local["mars_tariff"] = expit(odds(local["nearby_services"]) + delta(tariff))
    eligible, target, demo, pos, bills = europa_position.design(x, g)
    eta = europa_position.estimate(np.c_[demo, pos, bills / 5000], eligible, y, g, blocks)
    local["europa_position"] = np.where(target[:n], expit(delta(eta)), local["mars_tariff"])
    parts = missing_share.likelihood(missing_share.inputs(x, g), g)
    shares = missing_share.fit(parts, blocks, n)[0]
    p = expit(odds(local["europa_position"]) + delta(shares))
    local["missing_share"] = p

    cell = profiles(x, g)[0]
    masks, _, pool, paid = earth_residuals.populations(x, g, cell)
    recal = earth_residuals.recalibrate(x, g, ids, cell, y, blocks)
    pair = delta(signals(masks[0], recal, n, 16))
    solo = delta(earth_residuals.alone(x, pool, masks[1], blocks, n))
    spend = delta(earth_residuals.spending(x, paid, masks[2], blocks, n)).sum(0)
    revised = expit(odds(p) + pair + solo + spend)
    local["earth_residuals"] = revised
    earth, mars, _ = trappist.design(x, g)
    shift = delta(trappist.fit(earth, mars, blocks, n))
    local["trappist"] = expit(odds(revised) + shift)
    for v in candidates.values():
        lead = earth_transfer.select(p, revised, v["services"], masks[:, :n])
        v["earth_support"] = lead
        v["trappist"] = expit(odds(lead) + trappist.transfer(revised, lead, shift))
    for v in [local, *candidates.values()]:
        assert all(z.shape == (n,) and np.all((z > 0) & (z < 1)) for z in v.values())
    return earth[:n] != 0, mars[:n]


def check(x, y, g, ids, blocks):
    n = len(y)
    with np.load(europa_position.REPEAT) as z:
        fold = z["fold"]
        local = {"nearby_services": z["nearby_services"]}
        candidates = {k: {"services": z[k + "_services"]} for k in repeat_booking.BASES}
    earth, mars = finish(x, y, g, ids, blocks, local, candidates, "repeat")
    errors = {}
    for name in STAGES:
        if name == "mars_tariff":
            with np.load(europa_position.REPEAT) as z:
                expected = z[name]
        else:
            with np.load(CACHE / (name + ".npz")) as z:
                np.testing.assert_array_equal(ids, z["ids"])
                expected = z["repeat"][:n]
        np.testing.assert_allclose(local[name], expected, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(local[name] >= 0.5, expected >= 0.5)
        errors[name] = float(np.max(np.abs(local[name] - expected)))
    lead = json.loads(earth_transfer.DETAILS.read_text())["validation"]
    route = json.loads((REPORT / "trappist.json").read_text())["transfer"]["validation"]
    for k, v in candidates.items():
        tag = "repeat_" + k
        a, b, c = v["services"], v["earth_support"], v["trappist"]
        for before, after, row in ((a, b, lead[tag]["wide_services"]), (b, c, route[tag]["lead"])):
            result = booking3_eval.summary(y, g, fold, before, after)
            for field in ("fixed", "harmed", "net", "log_gain", "by_fold"):
                assert result[field] == row[field], (tag, field, result[field], row[field])
        for m, label in [(earth, "earth"), (mars, "mars")]:
            assert compare(y, b, odds(c) - odds(b), np.flatnonzero(m)) == route[tag][label]
    print("Repeat replay max differences", errors, flush=True)
    return errors


def run(only_check=False):
    x, y, g, ids, _, hard, blocks = trappist.load()
    errors = check(x, y, g, ids, blocks)
    if only_check:
        return
    n = len(y)
    previous = np.ones(n, bool)
    with np.load(CACHE / "trappist.npz") as z:
        for k in trappist.PANELS:
            previous &= (z["chosen" if k == "mixed" else k][:n] >= 0.5) != y
    hard &= previous
    assert previous.sum() == 1031 and hard.sum() == 725
    fold, local, candidates, inner, radii, peak = repeat_booking.models(x, y, g, ids, False, macro=True)
    segments = (g[:n] - 1) // booking3.MACRO_WIDTH
    for k, (t, q, p) in enumerate(inner):
        np.testing.assert_array_equal(q, np.flatnonzero(fold == k))
        np.testing.assert_array_equal(t, np.flatnonzero(fold != k))
        assert not np.intersect1d(segments[t], segments[q]).size
        assert p.shape == t.shape and np.all((p > 0) & (p < 1))
        blocks.append(("macro", t, q, y[t] - p, p * (1 - p)))
    earth, mars = finish(x, y, g, ids, blocks, local, candidates, "macro")
    final = local["trappist"]
    wrong = (final >= 0.5) != y

    def summarize(b, p):
        r = booking3_eval.summary(y, g, fold, b, p)
        r["segment_interval"] = paired(segments, y, b, odds(p) - odds(b))["interval"]
        return r

    stages = {}
    prior = local["global_pair"]
    for name in (*repeat_booking.BASES, "mars_neighborhood", *repeat_booking.NAMES, *STAGES):
        stages[name] = summarize(prior, local[name])
        prior = local[name]
    validation = {}
    # Prespecified supplementary comparison, separate from the original two candidates.
    supplemental = {}
    cell = profiles(x, g)[0]
    with np.load(trappist.LEAD) as z:
        _, counts, _ = compact_vote.prepare(ids[n:], cell[n:], z["parent"])
    folds = [q for _, q, _ in inner]
    for k, v in candidates.items():
        supplemental[k] = compact_vote.summary(y, g, cell[:n], v["base"], v["compact"], final, folds, counts)
        p = v["trappist"]
        rows = {name: summarize(b, p) for name, b in v.items() if name != "trappist"}
        a = v["earth_support"]
        for label, m in [("earth", earth), ("mars", mars)]:
            rows[label] = compare(y, a, odds(p) - odds(a), np.flatnonzero(m))
        assert rows["earth"]["net"] + rows["mars"]["net"] == rows["earth_support"]["net"]
        validation[k] = rows
        print(k, rows["earth_support"], rows["compact"]["net"], rows["earth"]["net"], rows["mars"]["net"])
    report = dict(
        protocol="dcafbdf",
        model="cfb4682",
        seed=booking3.MACRO_SEED,
        width=booking3.MACRO_WIDTH,
        primary="payer_age",
        segments=len(np.unique(segments)),
        orders=len(np.unique(g[:n])),
        rows=n,
        sizes=np.bincount(fold).tolist(),
        peak_mib=peak,
        repeat_replay_max_error=errors,
        limits="Previously seen labels. This split tests sensitivity to withheld consecutive orders with frozen choices. Intervals condition on fitted predictions. Local proxy anchors replace the public model. The full unlabeled manifest remains available.",
        stages=stages,
        candidates=validation,
        compact_vote=supplemental,
        selected_radii=radii,
        prior_all=int(previous.sum()),
        still_all=int((previous & wrong).sum()),
        prior_persistent=int(hard.sum()),
        still_persistent=int((hard & wrong).sum()),
        gap_to_98=int((n * 98 + 99) // 100 - (~wrong).sum()),
    )
    np.savez_compressed(
        DIR / "comparison.npz",
        ids=ids[:n],
        y=y,
        group=g[:n],
        fold=fold,
        **local,
        **{f"inner{i}": p for i, (_, _, p) in enumerate(inner)},
        **{k + "_" + name: p for k, v in candidates.items() for name, p in v.items() if name != "base"},
    )
    (REPORT / "block128.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(stages["trappist"], report["still_all"], report["gap_to_98"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay", action="store_true")
    with threadpool_limits(1):
        run(parser.parse_args().replay)
