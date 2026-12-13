"""Test three existing small changes together on matched references and additional whole-booking folds."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, ndtr
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    bill_ratios,
    europa_position,
    mars_ratio,
    missing_share,
    payer_pair,
    second_fares,
)
from experiments.local_d14.roster_contrasts import (
    ART,
    ROOT,
    REPORT,
    CACHE,
    align,
    archive,
    budgets,
    compare,
    odds,
    paired,
    profiles,
    receipt_features,
    sha256,
)
from experiments.fmixed_d14.run import inner_teacher
from experiments.solo_zones_d14.affinity import inputs
from full_roster_booking_validation_n23 import predictor
from online_iteration_d11 import freeze, replay

NAMES = ("mars_ratio", "missing_position", "receipt_mix")
SEED = 20270115
SOURCES = [ART / f"proposal_d14_{name}/prediction_packet.npz" for name in NAMES]
METHOD = "Add the three unit-weight log-odds changes to 59789584 once each. Replace the Europa personal estimate and never stack that replacement on top of another change."
SPLIT_METHOD = (
    "Apply mars_ratio, missing_position and the Earth changes from receipt_mix. "
    "A complete Mars bill receives only the mars_ratio correction."
)


def references(ids, y, g, old):
    base = {k: old[k][: len(y)] for k in ("legacy", "alternate")}
    with np.load(CACHE / "payer_age.npz") as z:
        for k, v in dict(ids=ids, y=y, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        base.update(mixed=z["chosen"][: len(y)], aligned=z["aligned"][: len(y)])
    for k, directory in [
        ("third", "booking3"),
        ("block", "block64"),
        ("repeat", "booking3_20270101"),
        ("macro", "block128"),
    ]:
        with np.load(CACHE / directory / "comparison.npz") as z:
            for field, v in dict(ids=ids[: len(y)], y=y, group=g[: len(y)]).items():
                np.testing.assert_array_equal(z[field], v)
            base[k] = z["payer_age"]
    return base


def design(x, g):
    cell = profiles(x, g)[0]
    total, count, home, pay = budgets(x, g, cell)
    high, solo = receipt_features(x, g, cell)
    pair = payer_pair.direction(total, *payer_pair.pairs(g, cell < 2, total))
    gap = second_fares.distance(total + 0.5 * count, second_fares.levels())
    price = pay & (((home == 0) & (gap <= 1)) | ((home == 1) & (gap > 30) & ~high))
    mars = mars_ratio.fields(bill_ratios.inputs(x, g))
    fixed = np.vstack([mars, high, solo, price, pair])
    fit_mask, replace, person, position, charges = europa_position.design(x, g)
    euro = np.c_[person, position, charges / 5000]
    missing = missing_share.likelihood(missing_share.inputs(x, g), g)
    return fixed, fit_mask, replace, euro, missing


def correction(data, y, g, t, q, d, w):
    assert not np.intersect1d(g[t], g[q]).size
    fixed, fit_mask, replace, euro, missing = data
    use = np.zeros(len(g), bool)
    use[t] = True
    z = np.vstack([fixed, missing_share.infer(missing, use)])
    a = z[:, t]
    slopes = (a @ d) / (np.array([8, 8, 8, 8, 8, 16, 8]) + a**2 @ w)
    up, down, high, solo, price, pair, imputed = z[:, q] * slopes[:, None]
    train = t[fit_mask[t]]
    coef = europa_position.fit(euro[train], y[train])
    assert np.all(z[:, q[replace[q]]] == 0)
    imputed[replace[q]] = odds(ndtr(euro[q[replace[q]]] @ coef))
    return np.stack([up + down, imputed, np.maximum(high, solo) + price + pair])


def adjusted(delta, base, replace):
    out = delta.copy()
    out[1, replace] -= odds(base[replace])
    return out


def metrics(y, g, base, delta, folds, cell, counts):
    total = delta.sum(0)
    valid = np.flatnonzero(np.isfinite(base))
    np.testing.assert_array_equal(np.isfinite(total), np.isfinite(base))
    if folds:
        np.testing.assert_array_equal(np.sort(np.concatenate(folds)), valid)

    def diff(p, change):
        row = compare(y, p, change, valid)
        row["orders"] = paired(g, y, p, change)
        if folds:
            row["by_fold"] = [compare(y, p, change, q)["net"] for q in folds]
            assert sum(row["by_fold"]) == row["net"]
        return row

    first = expit(odds(base) + delta[0])
    extra = total - delta[0]
    by_cell = [compare(y, first, extra, valid[cell[valid] == j]) for j in range(4)]
    num = np.array([r["fixed"] + r["harmed"] for r in by_cell])
    net = np.array([r["net"] for r in by_cell])
    weighted = float(counts @ (net / num)) if num.min() > 0 else None
    return dict(
        over_reference=diff(base, total),
        over_mars=diff(first, extra),
        extra_moves=num.tolist(),
        extra_net=net.tolist(),
        reweighted=round(weighted, 3) if weighted is not None else None,
    )


def additional(x, y, g, ids, data):
    n = len(y)
    raw = pd.read_csv(ROOT / "data/official/train.csv").drop(columns=["Transported", "Name"])
    np.testing.assert_array_equal(raw.PassengerId, ids[:n])
    fits = {k: predictor(k, raw, y.astype(bool)) for k in ("cat", "budget")}
    pred = {k: np.full(n, np.nan) for k in fits}
    features = np.c_[inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)]
    delta = np.full((3, n), np.nan)
    folds = []
    for i, (t, q) in enumerate(GroupKFold(6, shuffle=True, random_state=SEED).split(y, groups=g[:n])):
        assert not np.intersect1d(g[t], g[q]).size and np.isnan(delta[:, q]).all()
        p = inner_teacher(features, g, y, t)[t]
        delta[:, q] = correction(data, y, g, t, q, y[t] - p, p * (1 - p))
        for k, f in fits.items():
            pred[k][q] = f(t, q, i)
        folds.append(q)
    return pred, delta, folds


def routed(delta, cell, separate):
    if not separate:
        return delta
    v = delta.copy()
    v[2, cell == 2] = 0.0
    return v


def stress(prior, delta):
    before = prior >= 0
    base = prior + delta >= 0
    changed = base != before
    out = {}
    for factor in (0.8, 0.9, 1.1, 1.2):
        revised = prior + factor * delta >= 0
        out[str(factor)] = dict(
            withdrawn=int((changed & (revised != base)).sum()),
            added=int((~changed & (revised != base)).sum()),
        )
    return out


def run():
    x, y, g, ids, refs, _, blocks = bill_ratios.load()
    n = len(y)
    base = references(ids, y, g, refs)
    incumbent = refs["legacy"][n:]
    cell = profiles(x, g)[0]
    data = design(x, g)
    out = {}
    for name, t, q, d, w in blocks:
        out.setdefault(name, np.full((3, len(g)), np.nan))[:, q] = correction(data, y, g, t, q, d, w)
    pieces = align(out, n)
    test = adjusted(out["full"][:, n:], incumbent, data[2][n:])
    for path, d in zip(SOURCES, test, strict=True):
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            np.testing.assert_allclose(z["parent"], incumbent, rtol=0, atol=1e-12)
            np.testing.assert_allclose(odds(replay(z)) - odds(incumbent), d, rtol=0, atol=1.0e-9)
    additional_data = additional(x, y, g, ids, data)
    history = archive(ids[n:])
    for separate in (False, True):
        review(
            y,
            g,
            ids,
            cell,
            base,
            incumbent,
            pieces,
            test,
            blocks,
            history,
            data[2],
            additional_data,
            separate,
        )


def review(
    y, g, ids, cell, base, incumbent, pieces, test, blocks, history, replace, additional_data, separate
):
    n = len(y)
    tag_name, method = ("receipt_split", SPLIT_METHOD) if separate else ("receipt_union", METHOD)
    details = REPORT / f"{tag_name}.json"
    test = routed(test, cell[n:], separate)
    if separate:
        assert ((abs(test) > 1.0e-10).sum(0) <= 1).all()
    prior = odds(incumbent)
    total = test.sum(0)
    label = prior + total >= 0
    flips = label != (incumbent >= 0.5)
    first = prior + test[0] >= 0
    extra = label != first
    counts = np.bincount(cell[n:][extra], minlength=4)
    assert len(counts) == 4 and not np.any(extra & ~flips)
    near = min(int(np.sum(label != a)) for a in history.values())
    assert near > 0
    moves = ((prior + test) >= 0) != (incumbent >= 0.5)
    report = dict(
        method=method,
        limits="Selected after screening individual and combined candidates. Historical reference excludes 161 rows. Matched local references are payer_age, before these bill changes. All tests reuse labels. Reweighting across four payer groups is descriptive.",
        changed=int(flips.sum()),
        extra_over_mars=int(extra.sum()),
        additional_by_cell=counts.tolist(),
        nearest_submitted=near,
        components=NAMES,
        component_changes=moves.sum(1).tolist(),
        shared_decisions=int((moves.sum(0) > 1).sum()),
        joint_only=int((flips & ~moves.any(0)).sum()),
        validation={},
        weight_stress=dict(combined=stress(prior, total), mars_only=stress(prior, test[0])),
        after_inspecting_group_effects=separate,
        seed=SEED,
    )
    for k, b in base.items():
        tag = {"legacy": "fold", "alternate": "alt", "aligned": "fresh"}.get(k, k)
        folds = [q for name, _, q, _, _ in blocks if name == tag]
        delta = routed(adjusted(pieces[k], b, replace[:n]), cell[:n], separate)
        result = metrics(y, g, b, delta, folds, cell, counts)
        report["validation"][k] = result
        print(
            k, result["over_reference"]["net"], result["over_mars"]["net"], result["reweighted"], flush=True
        )
    pred, raw, folds = additional_data
    report["additional"] = {
        k: metrics(y, g, b, routed(adjusted(raw, b, replace[:n]), cell[:n], separate), folds, cell, counts)
        for k, b in pred.items()
    }
    for k, r in report["additional"].items():
        print(
            k, r["over_reference"]["net"], r["over_mars"]["net"], r["over_mars"]["by_fold"], r["reweighted"]
        )
    details.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    packet = dict(
        ids=ids[n:],
        parent=incumbent,
        old=np.full(len(incumbent), 0.5),
        new=expit(total),
        recipe="increment",
        weight=1.0,
    )
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=method,
        components=NAMES,
        sources={str(p.relative_to(ROOT)): sha256(p) for p in [*SOURCES, details]},
        net_over_reference_and_mars={
            k: [r["over_reference"]["net"], r["over_mars"]["net"]]
            for k, r in {**report["validation"], **report["additional"]}.items()
        },
    )
    name = freeze(tag_name, packet, evidence, batch="d14")
    np.testing.assert_array_equal(pd.read_csv(ART / name / "submission.csv").Transported, label)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
