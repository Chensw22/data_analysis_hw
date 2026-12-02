"""Audit repair coverage and fixed votes on a single passenger panel for release 59258194."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scored_causilo_incumbent import load as scored_anchor
from scored_context_incumbent import load as scored_combined, load_cluster
from kaggle_workflow import sha256

ART = ROOT/"artifacts"
OUT = ROOT/"reports/error_coverage_d02"
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
OLD = "legacy_28"
SCORED = "scored_causilo"
NATIVE = "native_causilo"
EXT = ["LightPFN", "TabFM", "TabICL", "Nori"]


def vote(columns, tie):
    count = np.sum(np.column_stack(columns), axis=1)
    return np.where(2*count == len(columns), tie, 2*count > len(columns))


def odds(p):
    return logit(np.asarray(p, dtype=float).clip(1e-7,1.-1e-7))


def audit():
    ids, target, lp, known, later = load_cluster()
    y = target.astype(bool)
    n = len(y)
    idx = pd.Index(ids[:n])
    lp = lp[:n]
    leader = lp >= .5
    raw = pd.read_csv(ROOT/"data/official/train.csv").drop(columns="Name")
    np.testing.assert_array_equal(ids[:n], raw.PassengerId)
    np.testing.assert_array_equal(y, raw.pop("Transported"))
    _, group = np.unique(raw.PassengerId.str[:4], return_inverse=True)
    assert known.sum() == 8532 and later.sum() == 1033 and not (later & ~known).any()
    assert (leader[known] == y[known]).sum() == 7178
    with np.load(ART/"dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        fold = z["folds"][0,:n]
    np.testing.assert_array_equal(later, known & (fold == 4))
    models = {}
    by_family = {}

    def include(name, family, array, binary=False):
        p = np.asarray(array)[:n]
        assert p.shape == (n,) and np.isfinite(p[known]).all(), name
        assert ((p[known] >= 0) & (p[known] <= 1)).all(), name
        if binary:
            assert p.dtype == bool
        models[name] = p if binary else p >= .5
        by_family.setdefault(family, []).append(name)

    with np.load(ART/"dec02_route_archived_corrections/actions.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["y"], y)
        old, actions = z["parent"][:n],z["full"][:n]
        assert old.dtype == actions.dtype == bool and actions.shape == (n,28)
        archive = json.loads((ROOT/"reports/nov23_matched_learning_curve/route_archived_corrections_on_later_bookings_d02.json").read_text())
        provenance = archive.get("sources", [])
        assert len(provenance) == 28
        for j in range(28):
            name = f"legacy_{j+1:02d}"
            include(name,OLD,old ^ actions[:,j],True)
    files = {
        "default_59254533":"proposal_rank_first_causilo_default", "anchor_59254610":"proposal_rank_first_causilo_incumbent",
        "archived_support_59255819":"proposal_rank_first_archive_support", "combined_59257434":"proposal_rank_first_combined_context",
        "cluster_59258194":"proposal_rank_first_cluster_context", "imputation_59258974":"proposal_rank_first_query_imputation",
        "soft_assignment_59259559":"proposal_rank_first_soft_cluster_assignment",
    }
    receipts = {}
    for name, folder in files.items():
        receipt, = (ROOT/"reports"/folder/"online_attempts").glob("*.json")
        rec = json.loads(receipt.read_text())
        assert rec["submission_ref"] == name.split("_")[-1] and rec["evaluation"]["Status"] == "COMPLETE"
        assert rec["file_sha256"] == sha256(ART/folder/"submission.csv")
        receipts[name] = rec["evaluation"]["Public Score"]
    with np.load(ART/"causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        include("default_59254533", SCORED, z["causilo_full"])
    include("anchor_59254610", SCORED, scored_anchor()[2])
    with np.load(ART/"causilo_disagreement_mean_archive_support.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        include("archived_support_59255819", SCORED, z["prediction"],True)
    include("combined_59257434", SCORED, scored_combined()[2])
    include("cluster_59258194", SCORED, lp)
    with np.load(ART/"causilo_imputation_d02/all_folds_query.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids[:n])
        np.testing.assert_array_equal(z["evaluated"],known)
        pi=expit(odds(lp)+.5*(odds(z["conditional"])-odds(z["native"])))
        include("imputation_59258974", SCORED, pi)
    soft = np.full(n, np.nan)
    for k in range(5):
        with np.load(ART/f"causilo_soft_clusters_d02/fold{k}.npz") as z:
            q = np.flatnonzero(known & (fold==k))
            np.testing.assert_array_equal(z["ids"],ids[q])
            soft[q]=expit(odds(lp[q])+.5*z["weight"]*(odds(z["runner_up"])-odds(z["closest"])))
    include("soft_assignment_59259559", SCORED, soft)
    with np.load(ART/"causilo_cluster_context_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids[:n])
        np.testing.assert_array_equal(z["evaluated"],known)
        include("causilo_light",NATIVE,z["original"])
        include("causilo_light_six_clusters",NATIVE,z["conditioned"])
    with np.load(ART/"causilo_spending_context_full.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        include("causilo_spending_context",NATIVE,z["conditional"])
    with np.load(ART/"lightpfn_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        include("lightpfn",EXT[0],z["lightpfn"])
    with np.load(ART/"tabfm_1_1_d02/four_member_all_probabilities.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["y"],y)
        np.testing.assert_array_equal(z["known"],known)
        p = np.full(n,np.nan)
        p[known] = z["comparable_probability"]
        include("tabfm_four",EXT[1],p)
    with np.load(ART/"tabicl_cluster_context_d02/aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids[:n])
        np.testing.assert_array_equal(z["evaluated"],known)
        include("tabicl_ordinary",EXT[2],z["scores"][:,0])
        include("tabicl_six_clusters",EXT[2],z["scores"][:,1])
    tag = "reserved-raw-80971"
    with np.load(ART/f"dec02_retrain_nori_fare_contexts/{tag}_aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"],ids)
        np.testing.assert_array_equal(z["y"],y)
        # These two released Nori scores have small overshoots; preserve their
        # original threshold decisions without treating them as calibrated probabilities.
        assert np.isfinite(z["probabilities"][:n,:2][known]).all()
        include("nori_raw",EXT[3],z["probabilities"][:,0]>=.5,True)
        include("nori_fare",EXT[3],z["probabilities"][:,1]>=.5,True)
        include("clean_trees","tree_reference",z["probabilities"][:,2])

    def check_context(train_ids,query_ids):
        assert not np.intersect1d(np.char.partition(train_ids,"_")[:,0],np.char.partition(query_ids,"_")[:,0]).size

    # Audit the actual five held query sets and support where different learners store predictions differently.
    for k in range(5):
        expected = ids[:n][known & (fold==k)]
        with np.load(ART/f"lightpfn_d02/fold{k}.npz") as z:
            assert np.isin(expected,z["ids"]).all()
            check_context(ids[z["train"]],z["ids"])
        with np.load(ART/f"dec02_retrain_nori_fare_contexts/{tag}_{k}.npz") as z:
            assert np.isin(expected,z["ids"]).all()
            check_context(ids[z["train"]],z["ids"])
        with np.load(ART/f"tabicl_cluster_context_d02/fold{k}_ordinary.npz") as z:
            np.testing.assert_array_equal(expected,z["query_ids"])
            check_context(z["support_ids"],z["query_ids"])
        filename = f"four_member_early_fold{k}" if k < 4 else "mps_members4_context7659_query1033"
        with np.load(ART/f"tabfm_1_1_d02/{filename}.npz") as z:
            t,q = (z["train_ids"],z["query_ids"]) if k < 4 else (z["context_ids"],z["ids"])
            assert np.isin(expected,q).all()
            check_context(t,q)
    right = {f: np.column_stack([models[s] == y for s in names]).any(1) for f,names in by_family.items()}
    missed = leader != y
    legacy_miss = (old != y) & ~right[OLD]
    baseline_gap = missed & legacy_miss
    after_scored = baseline_gap & ~right[SCORED]
    any_ext = np.logical_or.reduce([right[f] for f in EXT])
    final = after_scored & ~any_ext
    broader = final & ~right[NATIVE]
    all_blind = broader & ~right["tree_reference"]
    votes = {"current":leader, "old_anchor":old}
    family_votes = {}
    for f, names in by_family.items():
        family_votes[f] = vote([models[s] for s in names], old if f == OLD else models[names[0]])
        votes[f] = family_votes[f]
    votes["four_external_families"] = vote([family_votes[f] for f in EXT],family_votes["LightPFN"])
    votes["external_plus_current"] = vote([leader]+[family_votes[f] for f in EXT],leader)
    votes["all_families_equal"] = vote([family_votes[f] for f in [OLD,SCORED,NATIVE,*EXT,"tree_reference"]],leader)

    def summary(mask):
        def number(flag):
            return int(np.sum(mask & flag))
        def score(p):
            return {"correct":number(p==y), "accuracy":float(np.mean(p[mask]==y[mask])),
                    "fixed":number(missed & (p==y)), "harmed":number(~missed & (p!=y))}
        return {"n":int(mask.sum()), "current_errors":number(missed), "old_anchor_errors":number(old!=y),
                "old_anchor_and_28_all_wrong":number(legacy_miss),
                "old_gap_fixed_by_current":number(legacy_miss & ~missed),
                "current_errors_outside_legacy_reach":number(baseline_gap),
                "extra_scored_on_that_gap":number(baseline_gap & right[SCORED]),
                "extra_external_after_scored":number(after_scored & any_ext),
                "scored_and_legacy_and_external_all_wrong":number(final),
                "extra_native_causilo_after_all_three":number(final & right[NATIVE]),
                "extra_clean_trees_after_native":number(broader & right["tree_reference"]),
                "all_declared_predictions_wrong":number(all_blind),
                "external_coverage":{f:{"on_legacy_gap":number(baseline_gap & right[f]),
                        "on_remaining_after_scored":number(after_scored & right[f]),
                        "external_family_unique":number(after_scored & right[f] &
                            ~np.logical_or.reduce([right[g] for g in EXT if g!=f]))} for f in EXT},
                "votes":{k:score(v) for k,v in votes.items()}, "model_scores":{k:score(v) for k,v in models.items()}}

    personal = raw[["RoomService","Spa","VRDeck"]].gt(0).any(axis=1)
    retail = raw[["FoodCourt","ShoppingMall"]].gt(0).any(axis=1)
    strata = np.select([raw.CryoSleep.eq(True)&raw.HomePlanet.eq("Earth"), raw.CryoSleep.eq(True),personal&retail,personal,retail],
                       ["sleep_earth","sleep_other_or_unknown","mixed_spending","personal_only","retail_only"],default="no_observed_spend")
    cohorts = {}
    for name,scope in (("all",known),("later",later)):
        cohorts[name] = {}
        for s in np.unique(strata):
            vals = summary(scope & (strata==s))
            cohorts[name][s] = {j:vals[j] for j in ("n","current_errors","current_errors_outside_legacy_reach",
                                "extra_scored_on_that_gap","extra_external_after_scored","all_declared_predictions_wrong")}
            cohorts[name][s]["external_after_scored_by_family"] = {f:vals["external_coverage"][f]["on_remaining_after_scored"] for f in EXT}
    # Field and structure observations on the leading spending cohort only, split by old and later orders.
    deck = raw.Cabin.str.split("/").str[0].fillna("?")
    size = raw.groupby(group).PassengerId.transform("size").to_numpy()
    fields = {"raw_planet":raw.HomePlanet.fillna("?"), "deck":deck, "party_size":np.where(size==1,"solo","group"),
              "spending_fields":np.where(raw[FEES].isna().any(axis=1),"incomplete","complete"),
              "dominant_service":raw[FEES].fillna(0).idxmax(axis=1),
              "side":raw.Cabin.str.rsplit("/",n=1).str[-1].fillna("?")}
    observations={}
    mixed = strata=="mixed_spending"
    for field, column in fields.items():
        observations[field]={}
        for value in sorted(np.unique(column)):
            observations[field][value]={}
            for name, scope in (("earlier",known&~later),("later",later)):
                m = scope & mixed & (column == value)
                observations[field][value][name] = {"n":int(m.sum()),"current_errors":int((m&missed).sum()),
                     "all_wrong":int((m&all_blind).sum()),"all_wrong_true":int((m&all_blind&y).sum()),
                     "all_wrong_false":int((m&all_blind&~y).sum())}
    # This selection can be reproduced without an outcome; measure its base rate
    # before proposing a test on the retrospectively identified residual errors.
    unanim_negative = ~np.column_stack([old,*models.values()]).any(axis=1)
    room_dominant = mixed & (fields["dominant_service"] == "RoomService")
    actionable={}
    for name, subset in (("negative_incumbent",~leader),("unanimous_negative",unanim_negative)):
        actionable[name] = {}
        for period, scope in (("earlier",known & ~later),("later",later)):
            mask = room_dominant & scope & subset
            actionable[name][period] = {"total":int(mask.sum()),"true":int((mask&y).sum()),
                                         "false":int((mask&~y).sum()),"all_wrong":int((mask&all_blind).sum())}
    # Record a proposed, observable contrast with all charges available. The half
    # breakpoint has a simple interpretation and was inspected after choosing the cohort.
    complete = raw[FEES].notna().all(axis=1).to_numpy()
    retail_sum = raw[["FoodCourt","ShoppingMall"]].sum(axis=1).to_numpy()
    personal_sum = raw[["RoomService","Spa","VRDeck"]].sum(axis=1).to_numpy()
    for name, contrast in (("retail_at_least_half_personal",2*retail_sum>=personal_sum),
                           ("retail_below_half_personal",2*retail_sum<personal_sum)):
        actionable[name]={}
        for period,scope in (("earlier",known & ~later),("later",later)):
            mask=scope & room_dominant & ~leader & complete & contrast
            actionable[name][period]={"total":int(mask.sum()),"true":int((mask & y).sum())}
    assert np.array_equal(known & all_blind & y, known & unanim_negative & y)
    output={"reference":"59258194", "included":by_family, "legacy_source_provenance":provenance, "scored_receipts":receipts,
            "scope":{"all":summary(known), "later":summary(later)}, "cohorts":cohorts,"mixed_spending_fields":observations,
            "mixed_room_service_dominant_negative":actionable,
            "notes":["Known=8532 of 8693 official labeled rows. The later 1033 are a subset. Legacy releases and gates repeatedly used these labels for research.",
                "Old actions flip 59199611, not 59258194. Coverage always includes the unchanged old incumbent. Stage additions depend on the stated order.",
                "Coverage is per-passenger retrospective union. It does not define a predictor. Fixed votes give each variant one vote within a family, resolving ties by the first listed model (legacy ties to its original incumbent). The four-external vote ties to the first listed family, LightPFN; the all-families vote ties to the current incumbent.",
                "Two-cohort pilots including xRFM, late-only attention adapters and historical different booking panels are excluded. Legacy candidates encode previously repeated actions and do not all share the new outer training split.",
                "Names and test outcomes are unused. Subgroup figures are descriptive after label reuse."]}
    OUT.mkdir(exist_ok=True)
    (OUT/"audit.json").write_text(json.dumps(output,indent=2)+"\n")
    table=pd.DataFrame({"PassengerId":ids[:n],"fold":fold,"later":later,"y":y,"incumbent":leader,"old_anchor":old,
                        "cohort":strata,"old_anchor_and_28_all_wrong":legacy_miss,"after_scored":after_scored,
                        "after_external":final,"all_wrong":all_blind})
    for family,r in right.items():
        table[family+"_has_correct"] = r
    for name, decision in models.items():
        table[name] = decision
    table.loc[known].to_csv(OUT/"passenger_coverage.csv.gz",index=False,compression={"method":"gzip","mtime":0})
    print({k:v for k,v in output["scope"]["all"].items() if type(v)==int})


if __name__=="__main__":
    audit()
