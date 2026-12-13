"""Check the Earth corrections against the existing candidates before freezing an export."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from online_iteration_d11 import freeze, replay
from experiments.local_d14 import selective_full as wide, service_transfer as services
from experiments.local_d14.earth_residuals import NAMES, load, populations
from experiments.local_d14.europa_position import REPEAT
from experiments.local_d14.roster_contrasts import (
    ART,
    CACHE,
    REPORT,
    ROOT,
    archive,
    compare,
    odds,
    paired,
    profiles,
    sha256,
)

MODEL = CACHE / "earth_residuals.npz"
DETAILS = REPORT / "earth_transfer.json"
METHOD = (
    "Start with wide_services. Within the three Earth scopes adopt the revised local probability "
    "only if it moves in the same direction from both missing_share and wide_services."
)


def references(ids, x, y, g, cell, blocks):
    n = len(y)
    with np.load(wide.SOURCE) as src, np.load(services.LOCAL) as b1, np.load(CACHE / "f_density.npz") as b0:
        for z in (src, b1, b0):
            np.testing.assert_array_equal(z["ids"], ids)
        local = {k: src["chosen" if k == "mixed" else k][:n] for k in wide.PANELS}
        service = {k: odds(b1[k][:n]) - odds(b0[k][:n]) for k in ("aligned", "block")}

    def rebuild(vs, k, delta):
        p = vs["compact"]
        w = expit(odds(p) + wide.change(p, local[k], cell[:n]))
        return expit(odds(w) + services.apply(vs["base"], w, cell[:n], delta))

    for tag, vs, folds, k in wide.matched(ids, x, y, g, cell, blocks):
        yield tag, k, folds, vs["base"], vs["compact"], rebuild(vs, k, service[k])
    with np.load(REPEAT) as z:
        folds = [q for tag, _, q, _, _ in blocks if tag == "repeat"]
        for j, q in enumerate(folds):
            np.testing.assert_array_equal(np.flatnonzero(z["fold"] == j), np.sort(q))
        for s in ("global_pair", "blend", "payer_age"):
            yield "repeat_" + s, "repeat", folds, z[s], z[s + "_compact"], z[s + "_services"]

    roster, groups, truth, _, bases, splits, region = wide.prepare()
    for a, b in ((ids, roster), (g, groups), (y, truth)):
        np.testing.assert_array_equal(a, b)
    shifts = services.fit(services.design(services.inputs(x, g)), blocks, n)[0][0]
    for tag, vs, folds in wide.legacy(ids, x, y, g, cell, bases, splits, region):
        shift = shifts["alternate" if tag == "alt" else "legacy"]
        for k in wide.PANELS:
            yield tag + "_" + k, k, folds, vs["base"], vs["compact"], rebuild(vs, k, shift)


def select(old, new, prior, masks):
    delta = odds(new) - odds(old)
    gap = odds(new) - odds(prior)
    eligible = masks.any(0) & (np.abs(delta) > 1e-12)
    take = eligible & (delta * gap > 0)
    return np.where(take, new, prior)


def strata(base, prior, masks):
    reversal = (base >= 0.5) != (prior >= 0.5)
    return np.array([m & (reversal == r) for m in masks for r in (False, True)])


def evaluate(y, g, base, compact, prior, folds, old, new, masks, counts):
    final = select(old, new, prior, masks)
    ix = np.flatnonzero(np.isfinite(prior))
    d = odds(final) - odds(prior)
    summary = services.summary(g, y, prior, d, folds)
    summary["without_best_block"] = paired((g - 1) // wide.WIDTH, y, prior, d)["net_without_best"]
    cross = (old >= 0.5) != (new >= 0.5)
    prior_flip = (base >= 0.5) != (prior >= 0.5)

    def subset(m):
        return compare(y, prior, d, ix[m[ix]])

    cells = [subset(m) for m in strata(base, prior, masks)]
    changed = np.array([r["fixed"] + r["harmed"] for r in cells])
    net = np.array([r["net"] for r in cells])
    assert net.sum() == summary["net"]
    mix = dict(
        changed=changed.tolist(),
        net=net.tolist(),
        missing=int(counts[changed == 0].sum()),
        weighted=round(float((net / changed.clip(1)) @ counts), 3),
    )
    controls = dict(
        direct_shift=odds(new) - odds(old), replace=np.where(masks.any(0), odds(new) - odds(prior), 0.0)
    )
    return dict(
        rows=len(ix),
        correct=int(((final[ix] >= 0.5) == y[ix]).sum()),
        wide_services=summary,
        base=compare(y, base, odds(final) - odds(base), ix),
        compact=compare(y, compact, odds(final) - odds(compact), ix),
        new_flip=subset(~prior_flip),
        reversal=subset(prior_flip),
        local_cross=subset(cross),
        existing_disagreement=subset(~cross),
        mix=mix,
        controls={k: compare(y, prior, v, ix) for k, v in controls.items()},
    )


def subsamples(x, y, g, ids, cell, blocks, draws=64, seed=20270111):
    from experiments.local_d14 import earth_residuals as model

    rng = np.random.default_rng(seed)
    masks, _, pool, paid = populations(x, g, cell)
    n = len(y)
    out = {k: [] for k in ("aligned", "block", "repeat", "test")}
    for i in range(draws + 1):
        use = np.ones(len(g), bool) if i == 0 else rng.random(g.max() + 1)[g] < 0.75
        sub = []
        for name, t, q, d, w in blocks:
            active = use[t]
            sub.append((name, t[active], q, d[active], w[active]))
        res = model.recalibrate(x, g, ids, cell, y, sub)
        pair = model.signals(masks[0], res, n, 16)
        solo = model.alone(x, pool, masks[1], sub, n)
        bills = model.spending(x, paid, masks[2], sub, n)
        for k in ("aligned", "block", "repeat"):
            out[k].append(pair[0][k] + solo[0][k] + bills[0][k].sum(0))
        out["test"].append(pair[1] + solo[1] + bills[1].sum(0))
    return {k: np.stack(v) for k, v in out.items()}


def consistency(y, old, new, prior, masks, shifts):
    target = expit(odds(old) + shifts)
    np.testing.assert_allclose(target[0], new, rtol=0, atol=1e-10)
    forecasts = select(old, target, prior, masks) >= 0.5
    chosen = forecasts[0]
    flip = chosen != (prior >= 0.5)
    support = np.mean(forecasts[1:] == chosen, axis=0)
    out = {}
    for name, keep in [
        ("majority", support > 0.5),
        ("three_quarters", support >= 0.75),
        ("unanimous", support == 1),
    ]:
        m = flip & ~keep
        r = dict(removed=int(m.sum()))
        if y is not None:
            r["lost_correct"] = int((chosen[m] == y[m]).sum())
            r["regained"] = r["removed"] - r["lost_correct"]
            r["net"] = r["regained"] - r["lost_correct"]
        out[name] = r
    return out


def run():
    x, y, g, ids, refs, _, blocks = load()
    n = len(y)
    cell = profiles(x, g)[0]
    masks = populations(x, g, cell)[0]
    sources = [MODEL, REPORT / "earth_residuals.json", services.DETAILS, REPORT / "repeat_booking.json"]
    with np.load(MODEL) as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        new = {k: z["chosen" if k == "mixed" else k] for k in refs if k not in ("legacy", "alternate")}
    base = refs["legacy"][n:]

    def read(name):
        path = ART / f"proposal_d14_{name}/prediction_packet.npz"
        sources.append(path)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            np.testing.assert_allclose(z["parent"], base, atol=1e-12, rtol=0)
            return replay(z)

    compact, prior = read("compact"), read("wide_services")
    old, target = refs["mixed"][n:], new["mixed"][n:]
    final = select(old, target, prior, masks[:, n:])
    flip = (final >= 0.5) != (prior >= 0.5)
    changed = (final >= 0.5) != (base >= 0.5)
    backup = (compact >= 0.5) != (base >= 0.5)
    counts = strata(base, prior, masks[:, n:]) @ flip.astype(int)
    assert counts.sum() == flip.sum()
    nearest = min(int(((final >= 0.5) != v).sum()) for v in archive(ids[n:]).values())
    assert nearest > 0 and all(
        np.any((final >= 0.5) != pd.read_csv(p).Transported)
        for p in ART.glob("proposal_d14_*/submission.csv")
        if p.parent.name != "proposal_d14_earth_support"
    )
    test = dict(
        changed=int(changed.sum()),
        nearest=nearest,
        over_compact=int((changed != backup).sum()),
        shared_compact=int((backup & changed).sum()),
        over_wide_services=int(flip.sum()),
        orders=int(np.unique(g[n:][flip]).size),
        reversals=int((flip & ~changed).sum()),
        outside_both=int((flip & changed & ~backup).sum()),
        local_cross=int((flip & ((old >= 0.5) != (target >= 0.5))).sum()),
        counts=counts.tolist(),
    )
    print(test, flush=True)
    validation = {}
    draws = subsamples(x, y, g, ids, cell, blocks)
    stability = {"test": consistency(None, old, target, prior, masks[:, n:], draws["test"])}
    previous = json.loads(services.DETAILS.read_text())["validation"]
    for tag, k, folds, a, c, p in references(ids, x, y, g, cell, blocks):
        if tag in previous:
            row = compare(y, a, odds(p) - odds(a), np.flatnonzero(np.isfinite(a)))
            assert all(previous[tag]["base"][key] == value for key, value in row.items())
        r = evaluate(y, g, a, c, p, folds, refs[k][:n], new[k][:n], masks[:, :n], counts)
        if tag.startswith(("fresh_", "block_", "repeat_")):
            stability[tag] = consistency(y, refs[k][:n], new[k][:n], p, masks[:, :n], draws[k])
        validation[tag] = r
        print(tag, r["wide_services"]["net"], r["mix"]["weighted"], flush=True)
    assert len(validation) == 21 and previous.keys() <= validation.keys()
    assert all(
        r[key]["net"] > 0 and r[key]["log_gain"] > 0
        for r in validation.values()
        for key in ("base", "compact", "wide_services")
    )
    assert all(r["mix"]["missing"] == 0 and r["mix"]["weighted"] > 0 for r in validation.values())
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=METHOD,
        sources={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        fields=["net_over_reference", "net_over_compact", "net_over_wide_services"],
        validation={
            k: [r[v]["net"] for v in ("base", "compact", "wide_services")] for k, r in validation.items()
        },
        details=str(DETAILS.relative_to(ROOT)),
    )
    packet = dict(ids=ids[n:], parent=base, old=base, new=final, weight=1.0, recipe="increment")
    proposal = freeze("earth_support", packet, evidence, batch="d14")
    path = ART / proposal / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(path).Transported, final >= 0.5)
    test.update(proposal=proposal, sha256=sha256(path))
    report = dict(
        method=METHOD,
        test=test,
        limits="Exploratory with overlapping labels. Nine matched comparisons use proxy anchors, with payer_age primary. Twelve historical pairs combine different folds. Fold and rerouted omit 161 rows and can have calibration leakage. Bootstrap intervals exclude selection uncertainty.",
        strata=[name + "_" + kind for name in NAMES for kind in ("new", "reversal")],
        mix="Multiply net per flip in each stratum by the test flip count. Some groups are small.",
        attribution="new_flip and reversal compare wide_services with the anchor. local_cross and existing_disagreement compare the two local models. These are separate decompositions of the same change.",
        subsampling="Seed 20270111. Sample whole training bookings at 75% probability in 64 draws. Keep earlier models and inner tree predictions fixed. Refit three Earth terms and measure the effect of reverting flips below each support requirement to wide_services. Net relative to earth_support.",
        support=stability,
        validation=validation,
    )
    DETAILS.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
