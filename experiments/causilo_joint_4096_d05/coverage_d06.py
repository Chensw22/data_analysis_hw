"""Compare new frozen native votes and actual score transfers on prior consensus errors."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.coverage import remaining as previous
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.comb_local_weight_d05 import run as comb
from experiments.editable_booking_context_d05 import run as editable
from experiments.independent_booking_partition_d05.coverage import Ballots
from experiments.receipt_index_directions_d05.run import FEES, get_rows
from experiments.receipt_monotone_paths_d06 import run as curves
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART

REPORT = ROOT / "reports/causilo_capacity_interval_d06"
PRIMARY = {
    "causilo": ["causilo_long"],
    "comb": ["comb_double", "comb_paid_partition"],
    "tree": ["receipt_surface"],
    "predictlm": ["predictlm_eight"],
}
CONTROL = ["causilo_random_subset", "comb_double_shuffled", "comb_local_shuffled",
           "comb_partition_shuffled", "receipt_reversed", "receipt_shuffled"]
TRANSFER = ("causilo_long", "comb_double", "comb_paid_partition", "receipt_surface", "predictlm_eight")


def counts(mask, wrong):
    return dict(fixed=int((mask & wrong).sum()), harmed=int((mask & ~wrong).sum()))


def union(keys, flags):
    return np.logical_or.reduce([flags[k] for k in keys])


def read(tag, t, q, ids, y, pool_hash, comb_hashes):
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    path = ART / "causilo_joint_4096_d05" / f"{tag}.npz"
    assert sha256(path) == pool_hash
    with np.load(path) as z:
        for key, value in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], value)
        short = z["base"]
        long, sampled = z["p"]
    for mod in (comb, editable):
        path = mod.OUT / f"{tag}.npz"
        assert sha256(path) == comb_hashes[str(path.relative_to(ROOT))]
    cbase, cpair = comb.read(tag, ids, y, t, q)
    ebase, epair = editable.read(tag, ids, y, t, q)
    np.testing.assert_allclose(cbase[0], ebase[0], rtol=0, atol=1e-5)
    with np.load(comb.OUT / f"{tag}.npz") as z:
        local, locsham = z["p"][:, 0]
    tree, shape = curves.read(tag, ids, y, t, q)
    native = {
        "causilo_long": long, "causilo_nearest": short, "causilo_random_subset": sampled,
        "comb_global": cbase[0], "comb_local": local, "comb_local_shuffled": locsham,
        "comb_double": cpair[0, 0], "comb_double_shuffled": cpair[0, 1],
        "comb_paid_partition": epair[0, 0], "comb_partition_shuffled": epair[0, 1],
        "receipt_tree": tree[0], "receipt_surface": shape[0, 0], "receipt_reversed": shape[1, 0],
        "receipt_shuffled": shape[0, 1], "receipt_one_or_two_axes": shape[2, 0],
        "receipt_separate_axes": shape[3, 0], "predictlm_eight": author.load("predictlm", tag, ids, y),
    }
    increments = {
        "causilo_long": (short, long, sampled),
        "comb_double": (cbase[0], cpair[0, 0], cpair[0, 1]),
        "comb_paid_partition": (ebase[0], epair[0, 0], epair[0, 1]),
        "receipt_surface": (tree[0], shape[0, 0], shape[0, 1]),
    }
    return native, increments


def transfer_summary(ballots, mask, y, parent):
    wrong = parent != y
    methods = {}
    for name, flags in ballots.dissent.items():
        methods[name] = dict(initial_consensus=counts(mask & flags, wrong), all_held=counts(flags, wrong))
    changes = union(TRANSFER, ballots.dissent)
    comparison = union([k + "_control" for k in TRANSFER], ballots.dissent)
    return dict(per_forecast=methods,
                any_primary=dict(initial_consensus=counts(mask & changes, wrong), all_held=counts(changes, wrong)),
                any_control=dict(initial_consensus=counts(mask & comparison, wrong), all_held=counts(comparison, wrong)))


def strata(ids, rows, primary, wrong, score):
    x = pd.concat([pd.read_csv(ROOT / f"data/official/{s}.csv").drop(columns="Transported", errors="ignore")
                   for s in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(x.PassengerId, ids)
    solo = x.groupby(x.PassengerId.str[:4]).PassengerId.transform("size").to_numpy()[rows] == 1
    x = x.iloc[rows]
    a = x[FEES].to_numpy()
    complete = np.isfinite(a).all(axis=1)
    retail = a[:, [1, 2]].sum(axis=1)
    personal = a[:, [0, 3, 4]].sum(axis=1)
    paid, zero = complete & (retail + personal > 0), complete & (retail + personal == 0)
    mixed = (retail > 0) & (personal > 0)
    masks = {"all": np.ones(len(rows), bool), "solo": solo, "complete_paid_solo": paid & solo,
             "complete_zero": zero, "partial_receipt": ~complete, "complete_mixed": complete & mixed,
             "complete_mixed_solo": complete & mixed & solo, "personal_only": paid & (retail == 0),
             "retail_only": paid & (personal == 0),
             "solo_mixed_personal_dominates": solo & mixed & (personal > retail),
             "solo_mixed_retail_dominates_or_ties": solo & mixed & (personal <= retail),
             "recorded_cryo": x.CryoSleep.eq(True).to_numpy(),
             "zero_cryo_earth": zero & x.CryoSleep.eq(True).to_numpy() & x.HomePlanet.eq("Earth").to_numpy()}
    for planet in ("Earth", "Europa", "Mars"):
        masks[planet] = x.HomePlanet.eq(planet).to_numpy()
        masks[planet + "_solo_mixed"] = masks[planet] & solo & mixed
    result = {}
    for name, mask in masks.items():
        error = primary & mask & wrong
        result[name] = {
            "all_agree_rows": int((primary & mask).sum()), "wrong": int(error.sum()),
            "missed_transported": int((error & (score < .5)).sum()),
            "incorrectly_called_transported": int((error & (score >= .5)).sum()),
            "median_scored_confidence_on_errors": float(np.median(np.maximum(score[error], 1-score[error]))) if error.any() else None,
        }
    return result


def audit():
    previous_report, held, vote, eligible = previous()
    ids, y, members, known, later = load_members()
    rows = np.flatnonzero(known)
    yy = y[rows]
    wrong = vote != yy
    np.testing.assert_array_equal(held, ids[rows])
    assert int((eligible & wrong).sum()) == previous_report["remaining"] == 145
    references = {"59376537": members[0], "59425633": members.mean(0)}
    receipt, = (ROOT / "reports/proposal_rank_first_tied_probability_mean/online_attempts").glob("*.json")
    official = json.loads(receipt.read_text())
    assert official["submission_ref"] == "59425633" and official["evaluation"]["Public Score"] == "0.83586"
    np.testing.assert_array_equal((members[0, rows] >= .5)[eligible], vote[eligible])
    np.testing.assert_array_equal((references["59425633"][rows] >= .5)[eligible], vote[eligible])
    hist = Ballots(rows, vote)
    transfers = {name: Ballots(rows, value[rows] >= .5) for name, value in references.items()}
    hashes = json.loads((REPORT / "results.json").read_text())["inputs"]
    comb_hashes = json.loads((comb.REPORT / "retired_weight.json").read_text())["preserved"]
    st = author.states(ids)
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        native, deltas = read(tag, t, q, ids, y, hashes[tag], comb_hashes)
        for key, prob in native.items():
            family, model = key.split("_", 1)
            hist.save(family, model, q, prob)
        for name, base in references.items():
            ball = transfers[name]
            predictions = {key: replay(base[q], offset, np.stack([real, control]), .25, 1e-7)
                           for key, (offset, real, control) in deltas.items()}
            predictions["predictlm_eight"] = author.mixture(base[q], native["predictlm_eight"], st[q])
            position = np.clip(native["causilo_long"],
                               np.minimum(native["causilo_nearest"], native["causilo_random_subset"]),
                               np.maximum(native["causilo_nearest"], native["causilo_random_subset"]))
            ball.save("causilo", "full_amplitude", q,
                      replay(base[q], native["causilo_nearest"], native["causilo_long"], 1., 1e-7))
            ball.save("causilo", "interval", q, replay(base[q], position, native["causilo_long"], .25, 1e-7))
            for key, (real, control) in predictions.items():
                family, model = key.split("_", 1)
                ball.save(family, model, q, real)
                ball.save(family, model + "_control", q, control)
    for b in (hist, *transfers.values()):
        assert all(s.all() for s in b.seen.values())

    hist.primary.update(TRANSFER)
    summary, after_all = hist.summary(eligible, wrong)
    family_flags = {key: union(names, hist.dissent) for key, names in PRIMARY.items()}
    family_votes = np.stack(list(family_flags.values()))
    from_primary = family_votes.any(0)
    after_primary = eligible & ~from_primary
    controls = union(CONTROL, hist.dissent)
    summary.pop("two_primary_families")
    summary.update(two_primary_distinct_model_families=counts(eligible & (family_votes.sum(0) >= 2), wrong),
                   by_family={f: counts(eligible & a, wrong) for f, a in family_flags.items()},
                   controls=counts(eligible & controls, wrong),
                   controls_only_vs_primary=counts(eligible & controls & ~from_primary, wrong),
                   every_forecast={k: counts(eligible & v, wrong) for k, v in hist.dissent.items()},
                   controls_included=CONTROL, primary_by_family=PRIMARY)
    report = dict(
        previous="reports/author_ensemble_forecasts_d05/coverage.json",
        scope="Historical booking-held rows only. The initial population contains every old unanimous correct and wrong decision. A correct alternative vote alone is not a combined predictor. Counts for unions are coverage and may overlap across models. Comb's two primary recipes count as one family.",
        initial=dict(held=len(rows), prior_consensus=int(eligible.sum()), wrong=int((eligible & wrong).sum()),
                     right=int((eligible & ~wrong).sum())),
        native=summary, remaining_after_any_native=int((after_all & wrong).sum()),
        remaining_after_primary_native=int((after_primary & wrong).sum()),
        scored_transfers={name: transfer_summary(ballots, eligible, yy, references[name][rows] >= .5)
                          for name, ballots in transfers.items()},
        primary_unanimous_strata=strata(ids, rows, after_primary, wrong, references["59376537"][rows]),
    )
    report["followup"] = {
        "scope": "All solo passengers with a complete mixed personal and retail receipt in whole-booking validation. Never use membership in the consensus-error set as a training feature or a query gate.",
        "motivation": "Inspect the Earth_solo_mixed, Mars_solo_mixed and solo_mixed_personal_dominates rows above. These count remaining false negatives together with the available unanimous comparators and report how confident the scored reference was.",
        "question": "Can Earth and Mars provide transferable examples after correcting for their different joint spending distributions? Learn the relative retail amount at a given personal subtotal and the reverse conditional rank rather than assuming equal dollar amounts or independent marginal ranks transfer between planets.",
        "test": "In each outer training split fit per-origin empirical ranks on training bookings alone. Evaluate both conditional-rank orders (retail given personal, and personal given retail) with exact backoff in sparse positive-service patterns. Fit the outcome model on all eligible training bookings. Compare plain amounts, independent marginal rank normalization, joint conditional ranks and conditional ranks permuted within origin, personal-subtotal band and observed service pattern. Report early, late, Earth and Mars results and actual fixes and harms across the entire scored reference and on the prior unanimous cohort.",
        "related": ["cross_planet_spend_order_n23.py learns cross-origin pairwise ordering on raw/log amounts and shares.", "experiments/asymmetric_receipt_tails_d05/run.py compares class-conditional bivariate tail shapes.", "The proposed test separates per-origin joint covariate normalization from both of these treatments; the observed error distribution is exploratory."],
    }
    assert report["remaining_after_any_native"] + summary["any_native"]["fixed"] == 145
    assert report["remaining_after_primary_native"] + summary["primary"]["fixed"] == 145
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        result = audit()
    (REPORT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["native"]["primary"], result["native"]["any_native"], result["scored_transfers"]["59425633"]["any_primary"])
