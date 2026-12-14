"""Use reconstructed positions only as context for passengers with registered cabins."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    adjacent_party,
    adjacent_solo,
    cabin_recovery as cr,
    f_density,
    nearby_services,
    neighborhoods,
    signed_tariff,
)
from experiments.local_d15 import bill_structure as bs
from experiments.local_d15.linear_location import cv, panels

NAMES = ("donors", "reselect", "broad", "immediate")
FIELDS = ("G_solo", "F_density", "G_vr", "F_vr", "F_balance", "solo_next", "party_next")
RIDGE = (16, f_density.PENALTY, *([nearby_services.PENALTY] * 3), 16, 16)


def recover(x, ids):
    path = cr.ART / "cabin_slot_matching_d04/joint_planet.csv"
    assert (
        cr.sha256(path)
        == json.loads((cr.REPORT / "cabin_recovery.json").read_text())["reconstruction"]["source"]
    )
    data = pd.read_csv(path).set_index("PassengerId").reindex(ids)
    exact = data.exact.eq(True).to_numpy(bool)
    cv.equal(data.exact.notna(), x.Deck.isna())
    assert exact.sum() == 234
    fixed = x.copy()
    for field in ("Deck", "Side", "CabinNumber"):
        fixed.loc[exact, field] = data[field].to_numpy()[exact]
    return fixed, exact


def material(x, g, cell, registered):
    assert "Transported" not in x
    eligible = np.where(registered, cell, 5)
    solo = neighborhoods.solo_fields(x, eligible)[0]
    deck, side, pos, _, vr, bal = nearby_services.inputs(x, g)
    single = np.bincount(g)[g] == 1
    target = ~single & (((deck == "G") & (eligible == 4)) | (eligible == 0))
    services = nearby_services.design((deck, side, pos, target, vr, bal))
    density = f_density.density(pos, side, (eligible == 0) & single, deck == "F")[: f_density.LIMIT]
    fields = [
        solo,
        density,
        *services,
        adjacent_solo.field(x, g)[0][None] * registered,
        adjacent_party.field(x, g)[None] * registered,
    ]
    for a in fields:
        assert np.isfinite(a).all() and not a[:, ~registered].any()
    return fields


def offsets(pairs, t, q, labels, teacher):
    # Use the old training geometry for both the selected radius and its coefficient.
    residual = labels - teacher
    w = teacher * (1 - teacher)

    def select(fields, ridge):
        z = fields[:, t]
        grad = z @ residual
        steps = grad / (ridge + z**2 @ w)
        k = int((steps * grad).argmax())
        return k, steps[k]

    direct = []
    refit = []
    selected = []
    for (old, new), ridge in zip(pairs, RIDGE, strict=True):
        j, b = select(old, ridge)
        k, c = select(new, ridge)
        direct.append(b * (new[j, q] - old[j, q]))
        refit.append(c * new[k, q] - b * old[j, q])
        selected.append((j, k))
    direct = np.stack(direct)
    shift = np.stack([direct.sum(0), np.sum(refit, axis=0), direct[:-2].sum(0), direct[-2:].sum(0)])
    np.testing.assert_allclose(shift[0], shift[2] + shift[3], atol=1e-12)
    return shift, np.array(selected)


def forecasts(x, y, g, ids, base):
    n = len(y)
    cell = cv.at.profiles(x, g)[0]
    registered = x.Deck.notna().to_numpy(bool)
    fixed, exact = recover(x, ids)
    old, new = (material(z, g, cell, registered) for z in (x, fixed))
    pairs = list(zip(old, new, strict=True))
    diff = np.stack([np.any(abs(a - b) > 1e-8, axis=0) for a, b in pairs])
    pooled = cv.up.pooled_states.design(x, g)
    digest = cv.up.ar.tables(x, g)[1]
    parts = []
    summary = {}
    changes = []
    for name, f, p in panels(y, g, ids, base):
        food, ranked, raw, price = bs.price_parts(name, f, x, y, g, ids, cell, digest, pooled)

        def upgrade(a):
            return cv.upgrade(dict(ranked=ranked, food_density=a), raw, price)

        np.testing.assert_allclose(upgrade(food), p, atol=1e-10, rtol=0)
        delta = np.full((len(NAMES), len(y)), np.nan)
        key = "new" if name == "sixfold" else name
        for k, (t, q, teacher) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
            cv.equal(t, np.flatnonzero(f != k))
            cv.equal(q, np.flatnonzero(f == k))
            assert not np.intersect1d(g[t], g[q]).size
            delta[:, q], selected = offsets(pairs, t, q, y[t], teacher)
            changes.append(selected[:, 0] != selected[:, 1])
        assert np.isfinite(delta).all() and not delta[:, ~registered[:n]].any()
        after = np.stack([np.where(v == 0, p, upgrade(expit(logit(food) + v))) for v in delta])
        assert np.isfinite(after).all() and (after > 0).all() and (after < 1).all()
        parts.append((p, after))
        hit = (after >= 0.5) == y
        previous = (p >= 0.5) == y
        zero = cell[:n] == 4
        summary[name] = dict(
            before=int(previous.sum()),
            correct=hit.sum(1).tolist(),
            net_zero=(hit[:, zero].sum(1) - previous[zero].sum()).tolist(),
            shifts_over_01=(abs(delta) > 0.1).sum(1).tolist(),
            common_eligibility=int((abs(delta[0]) > 1e-8).sum()),
        )
        print(name, summary[name], flush=True)
    return parts, dict(
        protocol="eafbdd6a",
        filled=int(exact.sum()),
        decks=fixed.Deck[exact].value_counts().to_dict(),
        fields=FIELDS,
        any_radius_changed=dict(train=diff[:, :n].sum(1).tolist(), test=diff[:, n:].sum(1).tolist()),
        radius_switches=np.sum(changes, axis=0).tolist(),
        outer_folds=len(changes),
        methods=NAMES,
        totals=summary,
    )


def run():
    x, y, g, ids, base = cv.at.inputs()
    parts, details = forecasts(x, y, g, ids, base)
    score = cv.up.sleep_propensity.assess
    earlier, ok = score(y, g, parts[:-1], NAMES)
    last, _ = score(y, g, parts[-1:], NAMES)
    advance = ok and all(last["donors"][m][0] > 0 for m in ("net", "log_gain"))
    before, after = [np.stack([v[j] if j == 0 else v[j][0] for v in parts]) for j in (0, 1)]
    report = dict(
        **details,
        previous=earlier,
        sixfold=last,
        common_wrong=[int(((v >= 0.5) != y).all(0).sum()) for v in (before, after)],
        order=["mean", "lower", "upper"],
        advance=bool(advance),
        limits="Only the seven explicit neighbor terms change. Registered queries alone are updated. The donor reconstruction presumes consecutive cabin numbers. All splits reuse development outcomes.",
    )
    print(report["common_wrong"], report["radius_switches"], advance, flush=True)
    (cv.REPORT / "restored_neighbors.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
