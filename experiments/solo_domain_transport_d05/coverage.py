"""Measure coverage of the new solo forecasts on previously unanimous held passengers."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.flanking_cabin_classes_d05.coverage import remaining as previous
from experiments.solo_domain_transport_d05.evaluate import REPORT, OUT, VARIANTS, read
from experiments.solo_domain_transport_d05.weighted_null_readout import extract
from experiments.solo_donor_influence_d05.evaluate import read as influence
from experiments.solo_kernel_balance_d05.evaluate import read as kernel
from experiments.solo_donor_influence_d05.pool_readout import read as pooled
from experiments.solo_donor_influence_d05.replica import read as replica
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    last, held, vote, eligible = previous()
    ids, y, parent, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    _, g, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = n[g]
    solo = size[rows] == 1
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    bank = {}
    primary = {}
    cells = (
        pd.read_csv(ROOT / "data/official/train.csv", usecols=["Transported", "HomePlanet", "CryoSleep"])
        .astype("string")
        .fillna("?")
    )
    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix = q[size[q] == 1]
        pos = np.searchsorted(rows, ix)
        np.testing.assert_array_equal(rows[pos], ix)

        def add(key, value):
            p = np.asarray(value)
            dest = bank.setdefault(key, np.full(len(rows), np.nan))
            assert (
                np.isnan(dest[pos]).all()
                and len(pos) == len(p)
                and np.isfinite(p).all()
                and ((p >= 0) & (p <= 1)).all()
            )
            dest[pos] = p

        for fam, fn, methods in [
            *((kind, read, v[3]) for kind, v in VARIANTS.items()),
            ("kernel", kernel, ("shared", "map_a", "map_b")),
            ("pooled", pooled, ("pooled", "bank_a", "bank_b")),
            ("replica", replica, ("joint", "replica", "original")),
            *((kind, influence, ("both_guides", "guide_a", "guide_b")) for kind in ("influence", "target")),
        ]:
            idx, a, h, _ = fn(tag, fam, ids, y, t, q, size)
            np.testing.assert_array_equal(ix, idx)
            add(fam + "_base", a)
            for j, method in enumerate(methods):
                for a, p in zip(("real", "null"), h[j], strict=True):
                    name = fam + "_" + method + "_" + a
                    add(name, p)
                    if a == "real" and j == 0:
                        primary[name] = fam
        for src, suffix in (
            (OUT, ""),
            (OUT, "_context"),
            (ART / "solo_kernel_balance_d05", ""),
            (ART / "solo_donor_influence_d05", ""),
            (ART / "solo_donor_influence_d05", "_target"),
            (ART / "solo_donor_influence_d05", "_replica"),
        ):
            with np.load(src / f"{tag}{suffix}.npz") as z:
                v = z["scores"].reshape(-1, len(ix))
                for j, p in enumerate(v):
                    add(f"{src.name}{suffix}_native{j}", p)
        with np.load(OUT / f"{tag}_condition.npz") as z:
            raw = z["joint"].reshape(2, len(ix), 2, 2)
            for j in range(2):
                add(f"condition_marginal_{j}", raw[j, :, :, 1].sum(1))
                add(f"condition_conditional_{j}", raw[j, :, 1, 1] / raw[j, :, 1].sum(1))
        _, p, _ = extract(tag, ids, y, t, q, size, cells)
        add("mass_preserving_null", p)
        with np.load(ART / "solo_calibration_limits_d05" / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[ix])
            for key in ("base", "native", "head"):
                for j, p in enumerate(z[key].reshape(-1, len(ix))):
                    name = f"limits_{key}_{j}"
                    add(name, p)
                    if key == "head" and j == 0:
                        primary[name] = "limits"
    np.testing.assert_array_equal(
        np.isfinite(np.stack(list(bank.values()))), np.broadcast_to(solo, (len(bank), len(rows)))
    )
    masks = {k: np.isfinite(p) & ((p >= 0.5) != vote) for k, p in bank.items()}
    combined = np.logical_or.reduce(list(masks.values()))
    family = dict(context="weights", target="influence", pooled="influence", replica="influence")
    family_masks = {}
    for k, method in primary.items():
        fkey = family.get(method, method)
        family_masks[fkey] = masks[k] | family_masks.get(fkey, False)
    tally = np.sum(list(family_masks.values()), axis=0)
    wrong = y[rows] != vote

    def count(mask):
        return dict(fixed=int((mask & eligible & wrong).sum()), harmed=int((mask & eligible & ~wrong).sum()))

    raw = pd.read_csv(ROOT / "data/official/train.csv").iloc[rows]
    paid = (raw[["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]].to_numpy() > 0).any(1)
    strata = pd.DataFrame(dict(origin=raw.HomePlanet.fillna("?").to_numpy(), paid=paid, vote=vote))
    summaries = []
    for key, ii in strata.groupby(list(strata), sort=True).indices.items():
        m = eligible[ii] & solo[ii]
        fails = m & wrong[ii]
        if not fails.any():
            continue
        summaries.append(
            dict(
                origin=key[0],
                paid=bool(key[1]),
                vote=bool(key[2]),
                eligible=int(m.sum()),
                errors=int(fails.sum()),
                remaining=int((fails & ~combined[ii]).sum()),
                median_scored_probability=float(np.median(parent[rows[ii]][m])),
            )
        )
    rep = dict(
        prior_errors=last["remaining"],
        prior_solo_errors=int((eligible & wrong & solo).sum()),
        coverage_rows=int(solo.sum()),
        any_native=count(combined),
        primary=count(tally > 0),
        two_primary_families=count(tally >= 2),
        primary_families={k: count(v) for k, v in family_masks.items()},
        remaining=int((eligible & wrong & ~combined).sum()),
        remaining_solo=int((eligible & wrong & solo & ~combined).sum()),
        solo_strata=sorted(summaries, key=lambda z: -z["errors"]),
        heads={k: count(v) for k, v in masks.items()},
    )
    assert rep["prior_errors"] == rep["remaining"] + rep["any_native"]["fixed"]
    return rep, held, vote, eligible & ~combined


if __name__ == "__main__":
    rep, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(rep["any_native"], rep["remaining"], rep["remaining_solo"], flush=True)
