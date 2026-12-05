"""Audit newly covered unanimous errors and keep evidence from the new booking split separate."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from experiments.crossfit_name_effect_d05 import evaluate as names
from experiments.directional_donor_balance_d05 import evaluate as balance
from experiments.directional_vote_permutation_d05 import evaluate as perm
from experiments.local_class_boundary_d05 import logistic_report as slopes
from experiments.local_residual_process_d05 import evaluate as gp
from experiments.matched_set_likelihood_d05 import evaluate as sets
from experiments.native_receipt_index_d05 import evaluate as rotated
from experiments.receipt_index_directions_d05 import evaluate as receipts
from experiments.regional_query_assignment_d05 import evaluate as capacity
from experiments.view_disagreement_codes_d05.coverage import remaining as previous
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "independent_booking_partition_d05"
REPORT = ROOT / "reports" / OUT.name
GEOMETRY = (
    "booking_spanning_tree_d05",
    "booking_density_insertion_d05",
    "booking_witness_insertion_d05",
    "angular_booking_depth_d05",
    "local_class_boundary_d05",
)


class Ballots:
    def __init__(self, rows, vote):
        self.rows = rows
        self.vote = vote
        self.dissent = {}
        self.seen = {}
        self.primary = set()

    def save(self, family, tag, ask, pred):
        pred = np.asarray(pred)
        assert pred.shape[-1] == len(ask) and np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
        loc = np.searchsorted(self.rows, ask)
        np.testing.assert_array_equal(self.rows[loc], ask)
        for idx in np.ndindex(pred.shape[:-1]):
            name = family + "_" + tag + "".join(f"_{i}" for i in idx)
            seen = self.seen.setdefault(name, np.zeros(len(self.rows), bool))
            assert not seen[loc].any()
            seen[loc] = True
            dissent = self.dissent.setdefault(name, np.zeros(len(self.rows), bool))
            dissent[loc] = (pred[idx] >= 0.5) != self.vote[loc]
        if tag == "paired":
            assert pred.ndim == 3 and pred.shape[1] == 2
            self.primary.add(family + "_paired_0_0")

    def both(self, name, ask, before, after):
        self.save(name, "base", ask, before)
        self.save(name, "paired", ask, after)

    def summary(self, eligible, wrong):
        def count(change):
            return dict(
                fixed=int((eligible & change & wrong).sum()), harmed=int((eligible & change & ~wrong).sum())
            )

        any_vote = np.logical_or.reduce(list(self.dissent.values()))
        first = np.stack([self.dissent[name] for name in sorted(self.primary)])
        report = dict(
            native_forecasts=len(self.dissent),
            any_native=count(any_vote),
            primary=count(first.any(0)),
            two_primary_families=count(first.sum(0) >= 2),
            primary_families={n: count(self.dissent[n]) for n in sorted(self.primary)},
            scopes={n: int(v.sum()) for n, v in self.seen.items()},
        )
        return report, eligible & ~any_vote


def remaining():
    prior, held_ids, vote, eligible = previous()
    ids, y, _, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held_ids)
    wrong = y[rows] != vote
    assert int((eligible & wrong).sum()) == prior["remaining"]
    hist = Ballots(rows, vote)
    alternate = Ballots(rows, vote)
    graph = names.names(ids)
    _, _, paid = receipts.roster(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        folds, res = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~res & (folds != k)), np.flatnonzero(known & (folds == k))
        args = (tag, ids, y, t, q)
        b, p, counts, raw = names.read(*args, graph)
        mask = counts > 0
        hist.both("name", q[mask], b[..., mask], p[..., mask])
        hist.save("name", "raw", q[mask], raw[..., mask])
        b, p, _, raw = sets.read(*args)
        hist.both("matched_set", q, b, p)
        hist.save("matched_set", "raw", q, raw)
        source = sha256(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz")
        for name in GEOMETRY:
            with np.load(ART / name / f"{tag}.npz") as z:
                np.testing.assert_array_equal(z["q"], q)
                np.testing.assert_array_equal(z["ids"], ids[q])
                assert z["source"].item() == source
                hist.both(name, q, z["old"], np.stack([z["native"], z["displaced"]])[None])
        for name, reader in (("balance", balance.read), ("slopes", slopes.read)):
            b, p, _, _, raw = reader(*args)
            hist.both(name, q, b, p)
            hist.save(name, "raw", q, raw)
        b, p, *_ = gp.read(*args)
        hist.both("gaussian_process", q, b, p)
        for name, reader in (
            ("permutation", perm.read),
            ("receipt_curves", receipts.read),
            ("rotated_receipts", rotated.read),
            ("context_assignment", capacity.read),
        ):
            b, p = reader(*args)
            m = paid[q] if name in ("receipt_curves", "rotated_receipts") else np.ones(len(q), bool)
            hist.both(name, q[m], b[..., m], p[..., m])
        file = OUT / f"fold{k}.npz"
        with np.load(file) as z, np.load(OUT / f"fold{k}_readouts.npz") as audit:
            qa, ta = z["q"], z["t"]
            np.testing.assert_array_equal(z["ids"], ids[qa])
            np.testing.assert_array_equal(audit["ids"], ids[qa])
            np.testing.assert_array_equal(audit["labels"], y[qa])
            assert not np.isin(ids[ta].astype("U4"), ids[qa].astype("U4")).any() and audit[
                "source"
            ].item() == sha256(file)
            m = known[qa]
            pp = audit["p"][:, m]
            for j, name in ((1, "angular"), (3, "balance")):
                alternate.both(name, qa[m], pp[0], pp[j : j + 2][None])
            alternate.save(
                "tree_context",
                "individual",
                qa[m],
                np.stack([z["ordinary"][m], z["regional"][m], z["tree"][m], audit["parent"][m]]),
            )
        for name, reader in (("receipt_curves", receipts.read), ("permutation", perm.read)):
            m = known[qa] & (paid[qa] if name == "receipt_curves" else True)
            b, p = reader(f"alt{k}", ids, y, ta, qa)
            alternate.both(name, qa[m], b[..., m], p[..., m])
    report, remaining_mask = hist.summary(eligible, wrong)
    report["independent_assignment_on_prior_unanimous"] = alternate.summary(eligible, wrong)[0]
    report["independent_assignment_on_remaining"] = alternate.summary(remaining_mask, wrong)[0]
    _, g, sz = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = sz[g[rows]] == 1
    report.update(
        prior=prior["remaining"],
        remaining=int((remaining_mask & wrong).sum()),
        remaining_solo=int((remaining_mask & wrong & solo).sum()),
        remaining_paid_solo=int((remaining_mask & wrong & solo & paid[rows]).sum()),
    )
    assert report["prior"] == report["remaining"] + report["any_native"]["fixed"]
    return report, held_ids, vote, remaining_mask


if __name__ == "__main__":
    report, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        {
            k: report[k]
            for k in (
                "prior",
                "remaining",
                "any_native",
                "primary",
                "two_primary_families",
                "remaining_solo",
                "remaining_paid_solo",
            )
        }
    )
