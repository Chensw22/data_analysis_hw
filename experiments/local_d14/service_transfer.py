"""Apply the neighboring service corrections to compact_wide, with matched replays."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import selective_full as wide
from experiments.local_d14.nearby_services import load, inputs, design, fit, alternate
from experiments.local_d14.selective_full import (
    ART,
    CACHE,
    PANELS,
    ROOT,
    REPORT,
    WIDTH,
    profiles,
    odds,
    compare,
    paired,
    prepare,
    replay,
    archive,
    freeze,
    sha256,
)

PARENT = ART / "proposal_d14_compact_wide/prediction_packet.npz"
LOCAL = CACHE / "nearby_services.npz"
DETAILS = REPORT / "service_transfer.json"
METHOD = (
    "Start with compact_wide. Apply the three nearby_services residual terms to Earth parties, "
    "leaving paid passengers already reclassified by compact_wide versus the incumbent unchanged. "
    "No F solo density term."
)


def apply(base, prior, cell, delta):
    revised = (base >= 0.5) != (prior >= 0.5)
    return np.where((cell < 2) & revised, 0.0, delta)


def strata(base, prior, cell):
    return 2 * (cell < 2) + ((base >= 0.5) != (prior >= 0.5)).astype(int)


def summary(g, y, p, d, folds):
    ix = np.flatnonzero(np.isfinite(p))
    np.testing.assert_array_equal(np.sort(np.concatenate(folds)), ix)
    r = compare(y, p, d, ix)
    r["by_fold"] = [compare(y, p, d, q)["net"] for q in folds]
    assert sum(r["by_fold"]) == r["net"]
    r["interval"] = paired(g, y, p, d)["interval"]
    r["block_interval"] = paired((g - 1) // WIDTH, y, p, d)["interval"]
    return r


def reweight(y, base, prior, cell, d, counts):
    # This only checks sensitivity to the composition of changed predictions.
    groups = strata(base, prior, cell)
    valid = np.isfinite(prior)
    records = [compare(y, prior, d, np.flatnonzero(valid & (groups == k))) for k in range(4)]
    den = np.array([r["fixed"] + r["harmed"] for r in records])
    net = np.array([r["net"] for r in records])
    return dict(
        rows=den.tolist(),
        net=net.tolist(),
        missing=int(counts[den == 0].sum()),
        weighted=round(float((net / np.maximum(1, den)) @ counts), 3),
    )


def run():
    x, y, g, ids, _, _, blocks = load()
    n = len(y)
    roster, groups, truth, _, bases, splits, region = prepare()
    for a, b in ((ids, roster), (g, groups), (y, truth)):
        np.testing.assert_array_equal(a, b)
    cell = profiles(x, g)[0]
    data = inputs(x, g)
    z = design(data)
    main, radii = fit(z, blocks, n)
    ref = json.loads((REPORT / "nearby_services.json").read_text())
    assert radii == ref["selected_radii"]
    with np.load(wide.SOURCE) as old, np.load(LOCAL) as new, np.load(CACHE / "f_density.npz") as before:
        for f in (old, new, before):
            for k, v in dict(ids=ids, group=g, y=y).items():
                np.testing.assert_array_equal(f[k], v)
        local = {}
        for k in PANELS:
            name = "chosen" if k == "mixed" else k
            local[k] = old[name][:n]
            shift = np.r_[main[0][k], main[1]]
            np.testing.assert_allclose(odds(new[name]) - odds(before[name]), shift, rtol=0, atol=1e-10)
    controls = dict(
        labeled_only=fit(design(data, np.arange(len(ids)) < n), blocks, n)[0],
        training_only=fit(z, blocks, n, restrict=data)[0],
        penalty16=fit(z, blocks, n, 16)[0],
        ranked_teacher=fit(z, alternate(x, g, y, blocks), n)[0],
    )
    base = bases["test"]
    with np.load(PARENT) as src:
        np.testing.assert_array_equal(ids[n:], src["ids"])
        np.testing.assert_allclose(base, src["parent"], rtol=0, atol=1e-12)
        prior = replay(src)
    old = {}
    for k in wide.NAMES:
        with np.load(ART / f"proposal_d14_{k}/prediction_packet.npz") as src:
            np.testing.assert_array_equal(ids[n:], src["ids"])
            old[k] = replay(src)
    fresh = apply(base, prior, cell[n:], main[1])
    final = expit(odds(prior) + fresh)
    flip = (final >= 0.5) != (prior >= 0.5)
    changed = (final >= 0.5) != (base >= 0.5)
    counts = np.bincount(strata(base, prior, cell[n:])[flip], minlength=4)
    outside = np.all([(p >= 0.5) == (base >= 0.5) for p in (prior, *old.values())], axis=0)
    test = dict(
        changed=int(changed.sum()),
        from_wide=int(flip.sum()),
        outside=int((flip & outside).sum()),
        by_cell=np.bincount(cell[n:][flip], minlength=6).tolist(),
        strata=counts.tolist(),
        unprotected=int(((odds(prior) + main[1] >= 0) != (final >= 0.5)).sum()),
        distance={k: int(((p >= 0.5) != (final >= 0.5)).sum()) for k, p in old.items()},
        sensitivity={
            k: int(((odds(prior) + apply(base, prior, cell[n:], p[1]) >= 0) != (final >= 0.5)).sum())
            for k, p in controls.items()
        },
    )
    test["nearest_prior"] = min(int(((final >= 0.5) != p).sum()) for p in archive(ids[n:]).values())
    assert test["nearest_prior"] > 0 and all(
        not np.array_equal(final >= 0.5, pd.read_csv(csv).Transported)
        for csv in ART.glob("proposal_d14_*/submission.csv")
        if csv.parent.name != "proposal_d14_wide_services"
    )
    rows = {}
    recorded = json.loads(wide.DETAILS.read_text())["validation"]

    def record(label, vs, folds, k, source):
        b = vs["base"]
        a = vs["compact"]
        p = expit(odds(a) + wide.change(a, local[k], cell[:n]))
        ix = np.flatnonzero(np.isfinite(b))
        np.testing.assert_array_equal(np.isfinite(main[0][source]), np.isfinite(b))
        for name in ("base", "compact"):
            check = compare(y, vs[name], odds(p) - odds(vs[name]), ix)
            assert all(recorded[label][name][key] == v for key, v in check.items())
        delta = apply(b, p, cell[:n], main[0][source])
        dest = odds(p) + delta
        out = {}
        for name, q in dict(base=b, compact=a, wide=p).items():
            out[name] = summary(g[:n], y, q, dest - odds(q), folds)
        out["mix"] = reweight(y, b, p, cell[:n], delta, counts)
        variants = {tag: apply(b, p, cell[:n], v[0][source]) for tag, v in controls.items()}
        variants.update(unprotected=main[0][source], half=0.5 * delta)
        out["controls"] = {
            tag: [r["net"], r["log_gain"]] for tag, d in variants.items() for r in [compare(y, p, d, ix)]
        }
        out["outside"] = compare(
            y,
            p,
            delta,
            ix[np.all([(v[ix] >= 0.5) == (b[ix] >= 0.5) for v in (a, p, vs["balanced"])], axis=0)],
        )
        rows[label] = out
        print(
            label,
            out["base"]["net"],
            out["compact"]["net"],
            out["wide"]["net"],
            out["mix"]["weighted"],
            out["outside"]["net"],
            flush=True,
        )

    for tag, vs, folds in wide.legacy(ids, x, y, g, cell, bases, splits, region):
        for k in PANELS:
            record(tag + "_" + k, vs, folds, k, "alternate" if tag == "alt" else "legacy")
    for tag, vs, folds, k in wide.matched(ids, x, y, g, cell, blocks):
        record(tag, vs, folds, k, k)
    assert rows.keys() == recorded.keys() and len(rows) == 18
    assert all(
        row[k]["net"] > 0 and row[k]["log_gain"] > 0
        for row in rows.values()
        for k in ("base", "compact", "wide")
    )
    assert all(row["mix"]["missing"] == 0 and row["mix"]["weighted"] > 0 for row in rows.values())
    sources = [PARENT, LOCAL, wide.DETAILS, REPORT / "nearby_services.json"]
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=METHOD,
        sources={str(path.relative_to(ROOT)): sha256(path) for path in sources},
        fields=["net_over_reference", "net_over_compact", "net_over_wide"],
        validation={k: [v[tag]["net"] for tag in ("base", "compact", "wide")] for k, v in rows.items()},
        details=str(DETAILS.relative_to(ROOT)),
    )
    packet = dict(ids=ids[n:], parent=base, old=base, new=final, weight=1.0, recipe="increment")
    proposal = freeze("wide_services", packet, evidence, batch="d14")
    csv = ART / proposal / "submission.csv"
    np.testing.assert_array_equal(pd.read_csv(csv).Transported, final >= 0.5)
    test.update(proposal=proposal, sha256=sha256(csv))
    report = dict(
        method=METHOD,
        test=test,
        limits="All 18 comparisons reuse labels. Three historical references pair four different partitions with a shift held out on the reference split. Fold and rerouted omit 161 rows and may have calibration leakage. Six comparisons align the entire pipeline within training orders. The paid restriction followed subgroup inspection. Intervals condition on predictions and omit selection uncertainty.",
        mix="F and G Earth parties only. Strata G unchanged, G revised, F unchanged, F revised relative to the anchor before adding services. Multiply net change per flip by test flip counts in each stratum. This is a sensitivity check only. Some cells are small.",
        controls="Net and log likelihood gain over wide. Training only removes all query orders from the neighbor index. Labeled only removes test orders. Ranked teacher re-estimates only the nearby services coefficients and radii with a second tree feature set. Unprotected allows reversals on paid passengers. Outside covers rows unchanged by compact, balanced and wide versus anchor.",
        validation=rows,
    )
    DETAILS.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(test)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
