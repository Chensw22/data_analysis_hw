"""Two order-held TRAPPIST-1e adjustments and their transfer to earth_support."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from online_iteration_d11 import freeze, replay
from experiments.local_d14 import cryosleep, earth_residuals as parent, earth_transfer, nearby_services
from experiments.local_d14 import selective_full, service_transfer
from experiments.local_d14.earth_residuals import PANELS, save
from experiments.local_d14.roster_contrasts import (
    ART,
    CACHE,
    ROOT,
    archive,
    combine,
    compare,
    evaluate,
    odds,
    profiles,
    score,
    sha256,
    signals,
)

SOURCE = CACHE / "earth_residuals.npz"
LEAD = ART / "proposal_d14_earth_support/prediction_packet.npz"
METHOD = (
    "Starting at earth_support, move 75% of the logit gap toward the new local estimate only "
    "where the TRAPPIST-1e adjustment is negative and the new estimate is below earth_support."
)


def load():
    x, y, g, ids, refs, hard, blocks = parent.load()
    with np.load(SOURCE) as z:
        for k, v in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        for k in PANELS:
            refs[k] = z["chosen" if k == "mixed" else k]
            hard &= (refs[k][: len(y)] >= 0.5) != y
    assert hard.sum() == 743
    return x, y, g, ids, refs, hard, blocks


def design(x, g):
    solo = parent.populations(x, g, profiles(x, g)[0])[2]
    route = x.Destination.eq("TRAPPIST-1e").fillna(False).to_numpy(bool)
    port = x.Side.eq("P").fillna(False).to_numpy(bool)
    age = x.Age.to_numpy(float)
    core = solo & route & port
    contrast = ((age >= 13) & (age < 18)).astype(float) - ((age >= 18) & (age < 27))
    mars = cryosleep.groups(x, g)[0]
    multi = np.bincount(g)[g] > 1
    single = np.bincount(g, weights=mars)[g] == 1
    controls = dict(
        both_sides=solo * route * contrast,
        other_routes=solo * ~route * port * contrast,
        only_18_26=core & (contrast < 0),
        mars_all_routes=mars & multi & single,
        mars_any_count=mars & multi & route,
        mars_allow_solo=mars & single & route,
    )
    return core * contrast, mars & multi & single & route, controls


def fit(earth, mars, blocks, n):
    a = signals(earth, blocks, n, 8)
    b = signals(mars, blocks, n, 4)
    return combine(a, b, np.add)


def transfer(old, prior, shift, weight=selective_full.WEIGHT):
    gap = odds(old) + shift - odds(prior)
    return np.where(shift < 0, weight * np.minimum(gap, 0.0), 0.0)


def summary(y, prior, change, ix):
    r = compare(y, prior, change, ix)
    return [r["net"], r["log_gain"]]


def stress(y, g, prior, change, same, bands, test_counts):
    # Exclude one contiguous order range or adjust for the ages of test flips.
    flip = (odds(prior) + change >= 0) != (prior >= 0.5)
    gain = np.where(flip, np.where((prior >= 0.5) == y, -1, 1), 0)
    by_block = np.bincount((g[: len(y)] - 1) // selective_full.WIDTH, weights=gain)
    eligible = bands[:, : len(y)] & same & flip
    size = eligible.sum(1)
    net = eligible @ gain
    assert size.min() > 0
    return dict(
        without_best_block=int(gain.sum() - by_block.max()),
        counts=size.tolist(),
        net=net.tolist(),
        weighted=round(float((net / size) @ test_counts), 3),
    )


def sweep(x, y, g, ids, refs, blocks, earth, mars, main, alternate):
    cell = profiles(x, g)[0]
    n = len(y)
    prior_masks = parent.populations(x, g, cell)[0]
    with np.load(parent.SOURCE) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = {k: z["chosen" if k == "mixed" else k] for k in PANELS}
    base = refs["legacy"][n:]
    with np.load(LEAD) as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        np.testing.assert_allclose(base, z["parent"], rtol=0, atol=1e-12)
        lead = replay(z)
    local = refs["mixed"][n:]
    final = expit(odds(lead) + transfer(local, lead, main[1]))
    other = expit(odds(lead) + transfer(local, lead, alternate[1]))
    flip = (final >= 0.5) != (lead >= 0.5)
    reverse = (lead >= 0.5) != (base >= 0.5)
    assert not (flip & reverse).any() and np.all(final[flip] < 0.5)
    counts = np.array([int((flip & mask[n:]).sum()) for mask in (earth < 0, mars)])
    assert counts.sum() == flip.sum()
    test = dict(
        against_lead=int(flip.sum()),
        against_incumbent=int(((final >= 0.5) != (base >= 0.5)).sum()),
        earth_mars=counts.tolist(),
        reversals=int((flip & reverse).sum()),
        alternative_change=int(((final >= 0.5) != (other >= 0.5)).sum()),
    )
    age = x.Age.to_numpy(float)
    bands = np.array([(earth < 0) & (age >= j) & (age < j + 3) for j in (18, 21, 24)] + [mars])
    test_counts = (bands[:, n:] & flip).sum(1)
    assert test_counts.sum() == flip.sum()
    test["age_bands_then_mars"] = test_counts.tolist()
    print(test, flush=True)
    expected = json.loads(earth_transfer.DETAILS.read_text())["validation"]
    results = {}
    for tag, k, folds, a, compact, services in earth_transfer.references(ids, x, y, g, cell, blocks):
        p = refs[k][:n]
        prior = earth_transfer.select(old[k][:n], p, services, prior_masks[:, :n])
        ix = np.flatnonzero(np.isfinite(prior))
        assert expected[tag]["base"] == compare(y, a, odds(prior) - odds(a), ix)
        delta = main[0][k]
        change = transfer(p, prior, delta)
        alternative = transfer(p, prior, alternate[0][k])
        full = service_transfer.summary(g, y, prior, change, folds)
        unchanged = (prior >= 0.5) == (a >= 0.5)
        arms = [compare(y, prior, change, ix[mask[:n][ix]]) for mask in (earth < 0, mars)]
        assert sum(v["net"] for v in arms) == full["net"]
        rows = [compare(y, prior, change, ix[mask[:n][ix] & unchanged[ix]]) for mask in (earth < 0, mars)]
        moves = np.array([r["fixed"] + r["harmed"] for r in rows])
        net = np.array([r["net"] for r in rows])
        assert moves.min() > 0
        mix = dict(flips=moves.tolist(), net=net.tolist(), weighted=round(float((net / moves) @ counts), 3))
        controls = dict(
            direct=delta,
            two_way=np.where(delta * (odds(p) + delta - odds(prior)) > 0, odds(p) + delta - odds(prior), 0.0),
            alternate=alternative,
            **{str(w): transfer(p, prior, delta, w) for w in (0.5, 0.625, 0.875, 1.0)},
        )
        final_logit = odds(prior) + change
        results[tag] = dict(
            lead=full,
            earth=arms[0],
            mars=arms[1],
            mix=mix,
            base=summary(y, a, final_logit - odds(a), ix),
            compact=summary(y, compact, final_logit - odds(compact), ix),
            controls={label: summary(y, prior, d, ix) for label, d in controls.items()},
        )
        if tag.startswith(("fresh_", "block_", "repeat_")):
            results[tag]["stress"] = stress(y, g, prior, change, unchanged, bands, test_counts)
        print(tag, full["net"], mix["weighted"], results[tag]["controls"]["alternate"], flush=True)
    assert results.keys() == expected.keys()
    prior = archive(ids[n:])
    nearest = min(int(((final >= 0.5) != v).sum()) for v in prior.values())
    assert nearest > 0 and all(
        np.any((final >= 0.5) != pd.read_csv(path).Transported)
        for path in ART.glob("proposal_d14_*/submission.csv")
        if path.parent.name != "proposal_d14_trappist"
    )
    sources = [SOURCE, LEAD, earth_transfer.DETAILS]
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=METHOD,
        sources={str(path.relative_to(ROOT)): sha256(path) for path in sources},
        fields=["over_reference", "over_compact", "over_earth_support", "earth_alone", "mars_alone"],
        validation={
            k: [v["base"][0], v["compact"][0], v["lead"]["net"], v["earth"]["net"], v["mars"]["net"]]
            for k, v in results.items()
        },
        details="reports/local_d14/trappist.json",
    )
    packet = dict(ids=ids[n:], parent=base, old=base, new=final, weight=1.0, recipe="increment")
    name = freeze("trappist", packet, evidence, batch="d14")
    path = ART / name / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(path).Transported, final >= 0.5)
    test.update(proposal=name, sha256=sha256(path), nearest=nearest)
    return dict(
        method=METHOD,
        test=test,
        stress="Matched only. Net excluding the best block of 64 order numbers, plus the same mix check split by ages 18-20, 21-23, 24-26, then Mars.",
        mix="Net gain per changed row by Earth then Mars, for rows previously unchanged from the reference. Multiply by the number of test changes in each group. This checks composition only.",
        controls="Net and log likelihood gain over earth_support. Alternate changes the inner residual trees. The numerical keys change the weight on the negative logit gap.",
        validation=results,
    )


def run():
    x, y, g, ids, refs, hard, blocks = load()
    n = len(y)
    earth, mars, controls = design(x, g)
    active = (earth != 0) | mars
    assert not (mars & (earth != 0)).any()
    main = fit(earth, mars, blocks, n)
    first = signals(earth, blocks, n, 8)
    second = signals(mars, blocks, n, 4)
    original = np.ones(n, bool)
    revised = original.copy()
    rows = evaluate(y, g, refs, hard, main)
    for k in PANELS:
        original &= (refs[k][:n] >= 0.5) != y
        revised &= (odds(refs[k][:n]) + main[0][k] >= 0) != y
    for tag, k in [("fresh", "aligned"), ("third", "third"), ("block", "block"), ("repeat", "repeat")]:
        by_fold = [compare(y, refs[k], main[0][k], q)["net"] for name, _, q, _, _ in blocks if name == tag]
        assert sum(by_fold) == rows[k]["net"]
        rows[k]["by_fold"] = by_fold
    alt = fit(earth, mars, list(nearby_services.alternate(x, g, y, blocks)), n)
    controls = {
        k: score(y, refs, signals(v, blocks, n, 4 if k.startswith("mars") else 8))
        for k, v in controls.items()
    }
    for k, v, r in [("earth", earth, 8), ("mars", mars, 4)]:
        for pen in (r // 2, r * 2):
            controls[f"{k}_{pen}"] = score(y, refs, signals(v, blocks, n, pen))
    print(score(y, refs, main), score(y, refs, alt), flush=True)
    report = dict(
        method="For Earth G solo zero spenders on the port side contrast ages 13-17 and 18-26. For Mars E qualifying sleepers require a multi-passenger order with one eligible sleeper. Both adjustments apply only to TRAPPIST-1e. Fit on inner tree residuals with penalties 8 and 4.",
        limits="Exploratory screening included ages, sides, destinations, party composition, penalties and transfer weights. All five panels reuse labels. Nine matched comparisons have proxy anchors. Twelve historical comparisons mix partitions. Fold and rerouted omit 161 passengers. Intervals ignore selection.",
        source_sha256=sha256(SOURCE),
        populations={
            k: dict(
                train=int(m[:n].sum()),
                test=int(m[n:].sum()),
                positive=int(y[m[:n]].sum()),
                coefficient=float(np.mean(main[1][m[n:]])),
            )
            for k, m in [("earth_teens", earth > 0), ("earth_young", earth < 0), ("mars", mars)]
        },
        prior_common=int(hard.sum()),
        still_wrong=int((hard & revised).sum()),
        all_five=dict(
            before=int(original.sum()),
            after=int(revised.sum()),
            removed=int((original & ~revised).sum()),
            added=int((revised & ~original).sum()),
        ),
        score_fields=["net", "log_gain"],
        earth=score(y, refs, first),
        mars=score(y, refs, second),
        alternate=score(y, refs, alt),
        controls=controls,
        validation=rows,
        transfer=sweep(x, y, g, ids, refs, blocks, earth, mars, main, alt),
    )
    save("trappist", ids, y, g, refs, active, main, report, keys=PANELS)
    print(report["test"], report["all_five"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
