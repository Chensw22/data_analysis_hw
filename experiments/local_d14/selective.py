"""Replay selective transfers from the complete model onto the public incumbent.

The target model and direction were chosen on reused development labels.
The historical reference is incomplete. The two complete controls use
the exact four-fold split of the new predictions, without historical inputs.
"""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.earth_d14.worker import load_manifest, split
from experiments.local_d14.complete import CACHE
from experiments.local_d14.evaluate import ART, REPORT, ROOT, compare, odds, sha256
from experiments.local_d14.shortlist import archive
from experiments.roster_cells_d14.audit import audit
from experiments.roster_cells_d14.evaluate import matched, previous_changes
from experiments.roster_cells_d14.worker import profiles
from experiments.zone_d14.assess import paired
from experiments.zone_d14.paid import masks
from experiments.zone_d14.run import data
from online_iteration_d11 import freeze

SOURCE = CACHE / "itinerary.npz"
PARENT = ART / "proposal_d13_neighborhood/submission.csv"


def switches(base, target, paying, party):
    gap = odds(target) - odds(base)
    up = np.where(paying, np.maximum(0, gap), 0)
    group = np.where(party, gap, 0)
    return dict(
        all=gap, paid_up=up, paid_down=np.where(paying, np.minimum(0, gap), 0), party=group, joint=up + group
    )


def describe(y, g, base, d, folds, prior=None):
    valid = np.isfinite(base)
    row = compare(y, base, d, np.flatnonzero(valid))
    row["rows"] = int(valid.sum())
    row["order_bootstrap"] = paired(g, y, base, np.where(valid, d, np.nan))
    row["by_aligned_fold"] = [
        compare(y, base, d, np.flatnonzero(valid & (folds == k)))["net"] for k in range(4)
    ]
    assert row["net"] == sum(row["by_aligned_fold"])
    if prior is not None:
        row["outside_previous"] = compare(y, base, d, np.flatnonzero(valid & ~prior))
    return row


def previous(x, y, g, ids, cell, refs, views):
    n = len(y)
    touched = previous_changes(ids, g, y, x, refs)
    for key in ("fold", "alt"):
        parts = [views[key + str(k)][0] for k in range(5)]
        p = matched(key, cell, ids, g, y, refs[key], parts)[0][1]
        base = refs[key]
        extra = (cell[:n] < 2) & ((odds(base) + odds(p) >= 0) != (base >= 0.5))
        touched[key] |= extra
    return touched


def inputs():
    ids, g, y, held, history, views = data()
    n = len(y)
    x, labels, groups, roster = load_manifest()
    for a, b in ((ids, roster), (g, groups), (y, labels)):
        np.testing.assert_array_equal(a, b)
    cell = profiles(x, g)[0]
    with np.load(SOURCE) as z, np.load(CACHE / "aligned.npz") as ref:
        for k, v in dict(ids=ids, y=y, group=g).items():
            for a in (z, ref):
                np.testing.assert_array_equal(a[k], v)
        np.testing.assert_array_equal(cell, ref["cell"])
        folds = ref["folds"]
        for k in range(4):
            t, q = split("fresh" + str(k))
            np.testing.assert_array_equal(q, np.flatnonzero(folds == k))
            np.testing.assert_array_equal(t, np.flatnonzero(folds != k))
            assert not np.intersect1d(g[t], g[q]).size
        mixed, aligned = z["chosen"], z["aligned"]
        np.testing.assert_allclose(mixed[n:], aligned[n:], atol=1e-12, rtol=0)
        gl, regional = ref["global_pair"][:n], ref["regional"][:n]
    parent = history["fold"][n:]
    base = pd.read_csv(PARENT)
    np.testing.assert_array_equal(ids[n:], base.PassengerId)
    np.testing.assert_array_equal(parent >= 0.5, base.Transported)
    refs = dict(fold=history["fold"][:n], alt=history["alt"][:n], test=parent)
    touched = previous(x, y, g, ids, cell, refs, views)
    diagnostic, rerouted = audit()
    assert diagnostic["omitted"] == 161
    panels = dict(
        legacy_mixed=(refs["fold"], mixed[:n], "fold"),
        legacy_aligned=(refs["fold"], aligned[:n], "fold"),
        recalibrated=(rerouted, aligned[:n], None),
        alternate=(refs["alt"], aligned[:n], "alt"),
        global_pair=(gl, aligned[:n], None),
        global_regional=((gl + regional) / 2, aligned[:n], None),
    )
    party = (cell == 4) & (x.BookingSize.to_numpy() > 1)
    pay = masks(ids)[0]
    assert not np.any(party & pay)
    return ids, g, y, held, panels, touched, folds, pay, party, parent, aligned[n:]


def run():
    ids, g, y, held, panels, touched, folds, pay, party, parent, test = inputs()
    n = len(y)
    report = dict(
        description="Transfer the larger probability on decks E/G with positive spending. Optionally replace probabilities for Earth party passengers without positive spending using the full itinerary model. Groups are disjoint. Downward and full replacement are controls.",
        limitations="Exploratory rule after screening multiple populations on reused labels. Legacy replays omit 161 and may depend indirectly on labels through calibration. Recalibrated changes that calibration input only. Alternate uses another reference. Global controls cover the same four outer booking folds as aligned. Bootstrap resamples orders with fitted predictions fixed. The old reserve was used before. Comparisons overlap.",
        anchor="59789584",
        scheduled=False,
        methods={},
        missing={},
        test={},
    )
    known = np.isfinite(panels["legacy_aligned"][0])
    for name, mask in dict(paid=pay, party=party).items():
        omit = mask[:n] & ~known
        report["missing"][name] = dict(
            train=int(mask[:n].sum()), missing=int(omit.sum()), test=int(mask[n:].sum())
        )
        for key in ("legacy_mixed", "legacy_aligned"):
            v = panels[key][1]
            report["missing"][name][key + "_target_correct"] = int(((v[omit] >= 0.5) == y[omit]).sum())
    for key, (b, v, earlier) in panels.items():
        scored = {}
        for name, d in switches(b, v, pay[:n], party[:n]).items():
            row = describe(y, g, b, d, folds, touched.get(earlier))
            if earlier == "fold":
                row["old_reserve"] = compare(y, b, d, np.flatnonzero(held))
            scored[name] = row
        report["methods"][key] = scored
        print(
            key,
            {
                k: (r["net"], r["log_gain"], r.get("outside_previous", {}).get("net"))
                for k, r in scored.items()
            },
        )
    prev = archive(ids[n:])
    earlier = {}
    for file in sorted((ART / "local_d14/shortlist").glob("*.csv")):
        frame = pd.read_csv(file)
        np.testing.assert_array_equal(frame.PassengerId, ids[n:])
        earlier[file.stem] = frame.Transported.to_numpy()
    assert len(earlier) == 20
    current = parent >= 0.5
    seen = np.any(np.stack(list(earlier.values())) != current, axis=0)
    assert seen.sum() == 150
    for name, d in switches(parent, test, pay[n:], party[n:]).items():
        label = odds(parent) + d >= 0
        flip = label != current
        row = dict(
            changes=int(flip.sum()),
            new=int((flip & ~seen).sum()),
            only_raises=bool(not current[flip].any()),
            nearest_historical=min(int((label != p).sum()) for p in prev.values()),
            distances={k: int((label != v).sum()) for k, v in earlier.items()},
        )
        report["test"][name] = row
        print(name, row["changes"], row["new"], min(row["distances"].values()), row["nearest_historical"])
        if name not in ("paid_up", "joint"):
            continue
        assert row["nearest_historical"] > 0 and min(row["distances"].values()) > 0
        validation = {k: v[name] for k, v in report["methods"].items()}
        if not all(v["net"] > 0 and v["log_gain"] > 0 for v in validation.values()):
            continue
        new = np.where(pay[n:], np.maximum(parent, test), parent)
        if name == "joint":
            new = np.where(party[n:], test, new)
        np.testing.assert_array_equal(new >= 0.5, label)
        packet = dict(parent=parent, ids=ids[n:], old=parent, new=new, weight=1.0, recipe="increment")
        evidence = dict(
            reference=report["anchor"],
            exploratory=True,
            scheduled=False,
            method="Raise positive-spend E/G passengers to the higher of the parent and itinerary probability."
            + (
                " Replace Earth party members without positive spend by the itinerary probabilities."
                if name == "joint"
                else ""
            ),
            validation={
                k: {field: v[field] for field in ("rows", "fixed", "harmed", "net", "log_gain")}
                for k, v in validation.items()
            },
            sources={
                str(p.relative_to(ROOT)): sha256(p) for p in (SOURCE, PARENT, ART / "local_d14/reference.npz")
            },
            details="reports/local_d14/selective.json",
        )
        row["proposal"] = freeze("itinerary_" + name, packet, evidence, batch="d14")
    (REPORT / "selective.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
