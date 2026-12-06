"""Identify which new held predictions first disagree on previously unanimous passenger bookings."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.author_ensemble_forecasts_d05.coverage import remaining
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_joint_4096_d05 import coverage_d06 as past
from experiments.flextab_semantic_density_d06.run import forecasts
from experiments.flextab_semantic_reconstruction_d06.run import load as reconstruction
from experiments.gradient_context_d06 import run as gradient
from experiments.independent_booking_partition_d05.coverage import Ballots
from experiments.planet_spending_experts_d06.run import adjusted
from experiments.tabsil_roster_context_d05 import run as roster
from kaggle_workflow import sha256

XTAB = ROOT / "artifacts/xtab_d06"

PRIMARY = (
    "flex_native",
    "flex_quadratic",
    "reconstruction_real",
    "gradient_supervised",
    "xtab_pretrained",
    "planet_real",
    "roster_real",
)


def remaining_cohort():
    previous, held, vote, eligible = remaining()
    ids, y, members, known, _ = load_members()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    center = members.mean(0)
    wrong = vote != y[rows]
    assert (eligible & wrong).sum() == previous["remaining"]
    old = Ballots(rows, vote)
    updates = Ballots(rows, vote)
    versions = json.loads((past.REPORT / "results.json").read_text())["inputs"]
    comb = json.loads((past.comb.REPORT / "retired_weight.json").read_text())["preserved"]
    hashes = []
    for k in range(5):
        tag = f"fold{k}"
        t, q = gradient.get_rows(tag)
        alternatives, _ = past.read(tag, t, q, ids, y, versions[tag], comb)
        for name, pred in alternatives.items():
            old.save("earlier", name, q, pred)
        held_q, semantic, _ = forecasts(tag, ids, y, center)
        np.testing.assert_array_equal(q, held_q)
        for name, key in [
            ("native", "native_flextab"),
            ("quadratic", "quadratic"),
            ("linear", "lda"),
            ("shuffled", "shuffle"),
        ]:
            updates.save("flex", name, q, semantic[key])
        held_q, rec = reconstruction(tag, ids)
        np.testing.assert_array_equal(q, held_q)
        for name, pred in zip(("base", "real", "shuffled"), rec, strict=True):
            updates.save("reconstruction", name, q, pred)
        files = [
            gradient.OUT / f"{tag}.npz",
            XTAB / f"{tag}.npz",
            ROOT / "reports/planet_spending_experts_d06" / f"tree_{tag}.npz",
        ]
        with np.load(files[0]) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            for name, pred in zip(gradient.NAMES, z["p"], strict=True):
                updates.save("gradient", name, q, pred)
        with np.load(files[1]) as z:
            np.testing.assert_array_equal(z["query_ids"], ids[q])
            for name, key in [("pretrained", "iter_2k"), ("zero", "iter_0")]:
                updates.save("xtab", name, q, z[key])
        with np.load(files[2]) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            base = z["spending"]
            updates.save("planet", "spending", q, base)
            for name, shift in zip(("real", "shuffled"), z["delta"], strict=True):
                updates.save("planet", name, q, adjusted(base, shift))
        orig, expanded = roster.read(tag, ids, y, t, q)
        for name, pred in zip(("base", "real", "shuffled"), [orig[0], *expanded[0]], strict=True):
            updates.save("roster", name, q, pred)
        hashes.append({str(p.relative_to(ROOT)): sha256(p) for p in files})
    np.testing.assert_equal(all(s.all() for s in old.seen.values()), True)
    earlier = np.logical_or.reduce(list(old.dissent.values()))
    prior = json.loads((past.REPORT / "coverage.json").read_text())
    assert past.counts(eligible & earlier, wrong) == prior["native"]["any_native"]
    actual = eligible & ~earlier
    assert all(s.all() for s in updates.seen.values())
    updates.primary.update(PRIMARY)
    report, left = updates.summary(actual, wrong)
    report["per_model"] = {k: past.counts(actual & v, wrong) for k, v in updates.dissent.items()}
    report["prior"] = {"wrong": int((wrong & actual).sum()), "correct": int((~wrong & actual).sum())}
    report["remaining"] = past.strata(ids, rows, left, wrong, center[rows])
    assert report["any_native"]["fixed"] + report["remaining"]["all"]["wrong"] == report["prior"]["wrong"]
    report["scope"] = (
        "Native votes only, not blend decisions. Seven primary recipes include three that use the same FlexTab encoder. Multiple positive votes do not imply independent witnesses. The two-primary count is across recipes."
    )
    report["previous_sha256"] = sha256(past.REPORT / "coverage.json")
    report["input_hashes"] = hashes
    return report, held, vote, left


def audit():
    report, *_ = remaining_cohort()
    (gradient.REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["prior"], report["any_native"], report["primary"], report["remaining"]["all"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        audit()
