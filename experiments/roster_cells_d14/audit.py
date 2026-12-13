"""Read-only audit of the neighborhood calibration in the 59789584 replay.

The historical eight-fold reference and the five-fold regional fits each
exclude their own query bookings. They do not exclude the same bookings.
A path from an evaluation label to a prior used in calibration establishes
overlap of training inputs. It does not establish a particular sign flip or
a score gain. The perturbation below is not a nested validation estimate.
"""

import json
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import FEES, load_manifest
from experiments.local_d14.evaluate import (
    ART,
    OUT,
    adjustments,
    get_rows,
    load_members,
    odds,
    replay,
    sources,
)
from experiments.support_d13.run import raw, features, fit
from full_roster_booking_validation_n23 import data as legacy_split
from scored_partner_incumbent import load


def history(ids, g, y, known):
    # The eight-fold replay used in the December reference is distinct
    # from the earlier 6,954-row passenger-fold development experiment.
    frame, labels, groups, fold = legacy_split()
    n = len(y)
    for a, b in ((frame.PassengerId, ids[:n]), (labels, y), (groups.astype(int), g[:n])):
        np.testing.assert_array_equal(a, b)
    old = ART / "nov26_patched_cabins"
    with np.load(old / "known_0_1_2_3_4_5_6_7.npz") as z:
        np.testing.assert_array_equal(z["fold"], fold)
        v131 = z["prior"]
        np.testing.assert_array_equal(v131 >= 0, known)
    with np.load(ART / "dec02_audit_exact_profile_donors/aligned.npz") as z:
        for k, v in dict(known=known, ids=ids, y=y).items():
            np.testing.assert_array_equal(z[k], v)
        parent = z["parent"][:n]
    native = np.empty(n)
    for k in range(8):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert not np.isin(g[t], g[q]).any()
        path = ART / f"nov23_full_roster_booking_validation/mitra96_fold_{k}.npz"
        with np.load(path) as a, np.load(old / f"fold{k}.npz") as b:
            for key, value in dict(train=t, query=q, training_labels=y[t]).items():
                np.testing.assert_array_equal(a[key], value)
            for key, value in dict(t=t, q=q, train_y=y[t]).items():
                np.testing.assert_array_equal(b[key], value)
            np.testing.assert_allclose(a["p"], b["native"], atol=1e-6, rtol=0)
            native[q] = a["p"]
    same = (parent == v131) & (v131 == (native >= 0.5)) & known
    return fold, parent, same


def regional(tag, t, q, ids, g, members, prior):
    old, new = np.full((2, len(g)), np.nan)
    for c in range(6):
        train, r, roster, p, _ = sources(tag, c)
        assert np.isin(train, t).all() and np.isin(r, q).all() and np.isnan(old[r]).all()
        assert not np.isin(g[q], g[train]).any()
        np.testing.assert_array_equal(ids[r], roster)
        path = OUT / f"{tag}_{c}.npz"
        if tag == "fold4":
            path = ART / f"native_symmetry_d12/category_order/{tag}_{c}_1.npz"
        with np.load(path) as z:
            np.testing.assert_array_equal(r, z["q"])
            np.testing.assert_array_equal(train, z["support"])
            old[r], new[r] = p, z["p"]
    assert np.isfinite([old[q], new[q]]).all()
    return old[q], replay(
        dict(
            recipe="four_members", weight=0.5, old=old[q], new=new[q], members=members[:, q], parent=prior[q]
        )
    )


def audit():
    ids, y, prior, known, _ = load()
    x, truth, g, roster = load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, truth)
    _, _, members, _, _ = load_members()
    n = len(y)
    with np.load(OUT / "reference.npz") as z:
        for k, v in dict(ids=ids, y=y, known=known, group=g).items():
            np.testing.assert_array_equal(z[k], v)
        ref = z["primary"][:n]
    np.testing.assert_array_equal(np.isfinite(ref), known)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        fold5, reserved = z["folds"][0, :n], z["reserved"][:n]
    fold8, parent, same = history(ids, g, y, known)
    gate = dict(
        earth=x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool),
        zero=~x[FEES].gt(0).any(axis=1).to_numpy(),
    )
    active = known & (gate["earth"][:n] | gate["zero"][:n])
    historical = adjustments(ids, prior)
    data = raw(ids)
    coverage = np.zeros((2, n), int)
    replayed, perturbed, selective, rerouted = np.full((4, n), np.nan)
    result = dict(
        evaluated=int(known.sum()), omitted=int((~known).sum()), same_three_signs=int(same.sum()), folds={}
    )
    # The old sign entered before clipping and pooling. Subtracting it
    # at the calibration input is a sensitivity check only. Never alter
    # labels, neighborhood features, or the target passenger's prior.
    shift = np.where(parent, 1.0, -1.0) * np.log(2.0)
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        np.testing.assert_array_equal(t, np.flatnonzero((fold5 != k) & ~reserved))
        np.testing.assert_array_equal(q, np.flatnonzero((fold5 == k) & known))
        assert not np.intersect1d(g[t], g[q]).size
        local, before = regional(tag, t, q, ids, g, members, prior)
        query, F, _ = features(tag, ids, y, data)
        np.testing.assert_array_equal(query, q)
        corrections = np.zeros((4, len(q)))
        for kind, cols, weight, penalty in [("earth", slice(18, None), 2, 80), ("zero", slice(0, 18), 0, 24)]:
            X = F[:, cols]
            d = np.zeros_like(corrections)
            for j in range(4):
                ask = g[q] % 4 == j
                cal = q[~ask]
                assert not np.intersect1d(g[cal], g[q[ask]]).size

                def coef(p):
                    return fit(X[~ask], p, y[cal], penalty * len(q) / 1800, weight)

                d[0, ask] = X[ask] @ coef(prior[cal])
                # Use the original eight-member regional predictions for
                # calibration only. Their training rows are in this fold's t.
                d[3, ask] = X[ask] @ coef(local[~ask])
                eta = odds(prior[cal])
                d[1, ask] = X[ask] @ coef(expit(eta - shift[cal]))
                # For target in old fold h, the Mitra96 model used for a
                # calibration record outside h included the target label.
                for h in np.unique(fold8[q[ask]]):
                    m = ask & (fold8[q] == h)
                    cross = fold8[cal] != h
                    coverage[0, q[m]] = cross.sum()
                    coverage[1, q[m]] = np.sum(cross & same[cal])
                    d[2, m] = X[m] @ coef(expit(eta - shift[cal] * cross))
            d *= gate[kind][q]
            with np.load(ART.parent / f"experiments/support_d13/{kind}.npz") as z:
                np.testing.assert_allclose(expit(logit(prior[q]) + d[0]), z["held"][q], atol=1e-12, rtol=0)
            corrections += d
        np.testing.assert_allclose(corrections[0], historical[q], atol=1e-10, rtol=0)
        replayed[q], perturbed[q], selective[q], rerouted[q] = expit(odds(before) + corrections)
        result["folds"][tag] = dict(rows=len(q), active=int(active[q].sum()))
    np.testing.assert_allclose(replayed, ref, atol=1e-12, rtol=0)
    assert np.all(coverage[:, active] > 0)
    result.update(
        active=int(active.sum()),
        bookings=len(np.unique(g[:n][active])),
        max_replay_difference=float(np.nanmax(abs(ref - replayed))),
        calibration_rows_other_eight_fold=[
            int(v) for v in [coverage[0, active].min(), coverage[0, active].max()]
        ],
        minimum_other_fold_rows_with_same_three_signs=int(coverage[1, active].min()),
    )
    for key, p in [("subtract_all", perturbed), ("subtract_other_eight_folds_only", selective)]:
        result[key] = dict(
            probabilities_changed=int(np.sum(abs(p - ref) > 1e-8)),
            decisions_changed=int(np.sum((p >= 0.5) != (ref >= 0.5))),
            max_abs_change=float(np.nanmax(abs(p - ref))),
        )
    np.testing.assert_array_equal(np.isfinite(rerouted), known)
    result["regional_offset"] = dict(
        changed=int(((rerouted[known] >= 0.5) != (ref[known] >= 0.5)).sum()),
        correct=int(((rerouted[known] >= 0.5) == y[known]).sum()),
        description="Use same five-fold regional predictions for the calibration offsets and weighting only. This closes the identified path. The target still uses the legacy model.",
    )
    return result, rerouted


if __name__ == "__main__":
    with threadpool_limits(1):
        print(json.dumps(audit()[0], indent=2))
