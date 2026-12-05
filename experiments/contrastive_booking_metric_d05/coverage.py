"""Replay the new held forecasts on the previous unanimous predictions and reconcile eligible exports."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.global_bill_assignment_d05.coverage import remaining as prior_panel
from experiments.replicated_exclusion_d05.bagging import SEEDS
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity, verified_packet

REPORT = ROOT / "reports/contrastive_booking_metric_d05"


def remaining():
    previous, held, old, eligible = prior_panel()
    ids, y, _, known, _ = load_booking_conformity()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    wrong = old != y[known]
    assert previous["remaining"] == (eligible & wrong).sum() == 361
    index = pd.Index(held)
    banks = {}

    def save(name, passengers, prob):
        pos = index.get_indexer(passengers)
        p = np.asarray(prob)
        assert (
            len(np.unique(pos)) == len(pos)
            and pos.min() >= 0
            and p.shape == (len(pos),)
            and np.isfinite(p).all()
        )
        out = banks.setdefault(name, np.full(len(held), np.nan))
        assert np.isnan(out[pos]).all()
        out[pos] = p >= 0.5

    def heads(name, people, probs):
        for j, row in enumerate(probs.reshape(-1, len(people))):
            save(f"{name}_{j}", people, row)

    for k in range(5):
        tag = f"fold{k}"
        directory = ART / "contrastive_booking_metric_d05"
        with np.load(directory / f"{tag}_plan.npz") as z:
            q, routes, plans = z["q"], z["routes"], z["supports"]
        people = ids[q]
        for arm in range(2):
            v = np.full(len(q), np.nan)
            for c, s in enumerate(plans[arm]):
                use = routes[arm] == c
                with np.load(directory / f"{tag}_{arm}_{c}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], people[use])
                    np.testing.assert_array_equal(z["training"], ids[s])
                    np.testing.assert_array_equal(z["labels"], y[s])
                    v[use] = z["p"]
            save(f"regional_{arm}", people, v)
        for name, d, key in (
            ("spacing", "contrastive_spacing_ranks_d05", "p"),
            ("kernel", "orthogonal_receipt_kernel_d05", "pred"),
            ("calibrated", "calibrated_view_kernels_d05", "p"),
            ("split", "replicated_exclusion_d05", "pred"),
            ("curvature", "two_tailed_booking_ranks_d05", "pred"),
            ("opposing", "pooled_opponent_spacing_d05", "pred"),
        ):
            with np.load(ART / d / f"{tag}.npz") as z:
                np.testing.assert_array_equal(z["ids"], people)
                ps = z[key]
                heads(name, people, ps)
                if name in ("curvature", "opposing"):
                    p = expit(np.average(logit(ps.clip(1e-7, 1 - 1e-7)), axis=0, weights=[0.5, 0.25, 0.25]))
                    save(name + "_pooled", people, p[1])
                if name == "calibrated":
                    save("spline_only", people, z["base"])
                    save("calibrated_real", people, expit(logit(ps[:, 0].clip(1e-7, 1 - 1e-7)).mean(0)))
        for seed in SEEDS:
            with np.load(ART / "bagged_exclusion_d05" / f"{tag}_{seed}.npz") as z:
                np.testing.assert_array_equal(z["ids"], people)
                heads(f"bag_{seed}", people, z["pred"])
        with np.load(ART / "asymmetric_receipt_tails_d05" / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["ids"], people)
            heads("receipt", people, z["p"])
    assert all(np.isfinite(a).all() for a in banks.values())
    # Only expose billing-law objections on passengers with two or more positive services.
    frame = pd.read_csv(ROOT / "data/official/train.csv")
    np.testing.assert_array_equal(frame.PassengerId.to_numpy()[known], held)
    from experiments.global_bill_assignment_d05.run import FEES

    paid = (frame[FEES].to_numpy()[known] > 0).sum(1) >= 2
    dissent = {k: ((a != old) & paid if k.startswith("receipt_") else a != old) for k, a in banks.items()}

    def count(flags):
        return dict(
            fixed=int((eligible & flags & wrong).sum()), harmed=int((eligible & flags & ~wrong).sum())
        )

    any_vote = np.logical_or.reduce(list(dissent.values()))
    # Several ranking alternatives reuse the same embedding and the same source bookings.
    primary = {
        "regional_tabicl": dissent["regional_0"],
        "bill_law": dissent["receipt_2"],
        "residual_kernel": dissent["kernel_2"] | dissent["calibrated_real"],
        "booking_ranks": dissent["spacing_2"] | dissent["curvature_pooled"] | dissent["opposing_pooled"],
    }
    report = dict(
        prior_misses=361,
        any_forecast=count(any_vote),
        primary_union=count(np.logical_or.reduce(list(primary.values()))),
        two_primary_families=count(np.sum(list(primary.values()), axis=0) >= 2),
        primary={k: count(f) for k, f in primary.items()},
        remaining=int((eligible & wrong & ~any_vote).sum()),
        native_heads=len(banks),
        scope="Retrospective union of the replayed native forecasts, including matched controls and the individual booking splits. Billing votes require at least two positive services. Primary family counts pool related readouts and do not imply statistical independence.",
    )
    return report, held, old, eligible & ~any_vote


def duplicates():
    parent = "proposal_rank_first_crossfit_conformity_ranks"
    _, official = verified_packet(parent, "prediction_packet.npz", "59376537", "0.83586")
    reference = ART / parent / "submission.csv"
    evidence = {}
    for slug in ("two_tailed_booking_ranks", "averaged_spacing_tails"):
        name = "proposal_rank_first_" + slug
        folder = ART / name
        manifest = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
        csv = folder / "submission.csv"
        assert csv.read_bytes() == reference.read_bytes()
        assert manifest["sha256"] == sha256(csv) == sha256(reference)
        assert manifest["model_sha256"] == sha256(folder / "prediction_packet.npz")
        np.testing.assert_array_equal(pd.read_csv(csv), official)
        evidence[name] = dict(
            file_sha256=manifest["sha256"],
            probability_packet_sha256=manifest["model_sha256"],
            identical_decisions=manifest["rows"],
            submission_ref=59376537,
        )
    return evidence


if __name__ == "__main__":
    report, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    equivalence = duplicates()
    (REPORT / "equivalent_exports.json").write_text(json.dumps(equivalence, indent=2) + "\n")
    print(
        report["any_forecast"],
        report["primary_union"],
        report["two_primary_families"],
        report["remaining"],
        len(equivalence),
    )
