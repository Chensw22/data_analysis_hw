"""Count distinct native forecast disagreements on previously unanimous held passengers."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.budget_edge_density_d05.coverage import remaining as previous
from experiments.budget_edge_density_d05.evaluate import roster
from experiments.booking_subset_energy_d05.evaluate import integrate, by_size, REPORT
from experiments.booking_bill_permanent_d05 import evaluate as permanent
from experiments.booking_bill_permanent_d05 import ownership_readout as ownership
from experiments.booking_insertion_d05 import evaluate as insertion
from experiments.solo_bill_matching_d05 import evaluate as solo
from experiments.family_bill_transfer_d05 import evaluate as family
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prior, held, vote, eligible = previous()
    ids, y, _, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    _, group, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = n[group]
    paid = roster(ids)[2]
    paid_solo = paid & (size == 1)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    bank = {}
    primary = {}
    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as z:
            ordinary = z["p"]
        full = np.sort(np.concatenate([m.ravel() for m in by_size(ids, q).values()]))

        def record(key, idx, p):
            p = np.asarray(p)
            assert p.shape == (len(idx),) and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            pos = np.searchsorted(rows, idx)
            np.testing.assert_array_equal(rows[pos], idx)
            dest = bank.setdefault(key, np.full(len(rows), np.nan))
            assert np.isnan(dest[pos]).all()
            dest[pos] = p

        def heads(name, idx, p, category):
            for i, method in enumerate(p):
                for j, prob in enumerate(method):
                    key = f"{name}_{i}_{j}"
                    record(key, idx, prob)
                    if i == j == 0:
                        primary[key] = category

        pred, valid, *_ = integrate(tag, ids, y, t, q, ordinary, 1.0)
        np.testing.assert_array_equal(q[valid], full)
        heads("subset_energy", full, pred[:, :, valid], "subset")
        pred, valid, *_ = permanent.read(tag, ids, y, t, q, ordinary)
        heads("permanent_cavity", q[valid], pred[:, :, valid], "ownership")
        for kind in ("others", "direct"):
            ix, base, h, extra = ownership.read(tag, kind, ids, y, t, q)
            heads("ownership_" + kind, ix, h, "ownership")
            for j, v in enumerate(base):
                record(f"ownership_{kind}_base{j}", ix, v)
            if kind == "direct":
                for j, mat in enumerate(extra):
                    for i, v in enumerate(mat.reshape(-1, len(ix))):
                        record(f"ownership_raw{j}_{i}", ix, v)
        ix, base, h, *_ = insertion.read(tag, ids, y, t, q, size)
        heads("insertion", ix, h, "position")
        for i, v in enumerate(base):
            record(f"insertion_base{i}", ix, v)
        for kind in ("original", "replica", "agreement", "pooled", "integrated"):
            ix, b, h, _, raw = solo.read(tag, ids, y, t, q, paid_solo, kind)
            heads("solo_" + kind, ix, h, "solo_matching")
            for i, v in enumerate(b):
                record(f"solo_{kind}_base{i}", ix, v)
            for i, v in enumerate(raw.reshape(-1, len(ix))):
                record(f"solo_{kind}_raw{i}", ix, v)
        ix, b, h = family.read(tag, ids, y, t, q, paid_solo)
        heads("family_transfer", ix, h, "family_transfer")
        record("family_transfer_base", ix, b)
    deviations = {name: np.isfinite(p) & ((p >= 0.5) != vote) for name, p in bank.items()}
    combined = np.logical_or.reduce(list(deviations.values()))
    families = {
        v: np.logical_or.reduce([deviations[k] for k, label in primary.items() if label == v])
        for v in sorted(set(primary.values()))
    }
    tally = np.sum(list(families.values()), axis=0)
    wrong = y[rows] != vote

    def count(m):
        return dict(fixed=int((m & eligible & wrong).sum()), harmed=int((m & eligible & ~wrong).sum()))

    left = eligible & ~combined
    rep = dict(
        prior=prior["remaining"],
        native_forecasts=len(bank),
        any_native=count(combined),
        primary=count(tally > 0),
        two_primary_families=count(tally >= 2),
        primary_families={k: count(v) for k, v in families.items()},
        remaining=int((left & wrong).sum()),
        remaining_solo=int((left & wrong & (size[rows] == 1)).sum()),
        remaining_paid_solo=int((left & wrong & paid_solo[rows]).sum()),
        scopes={k: int(np.isfinite(v).sum()) for k, v in bank.items()},
        heads={k: count(v) for k, v in deviations.items()},
    )
    assert rep["prior"] == rep["remaining"] + rep["any_native"]["fixed"]
    return rep, held, vote, left


if __name__ == "__main__":
    report, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print({k: v for k, v in report.items() if k not in ("heads", "scopes")})
