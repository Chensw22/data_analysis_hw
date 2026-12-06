"""Audit genuine native held forecasts against the original 138/2681 old unanimity cohort."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05 import run as full
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.gradient_context_d06.coverage import remaining_cohort
from experiments.new_foundation_models_d05 import run as small
from experiments.receipt_index_directions_d05.run import FEES
from kaggle_workflow import sha256

REPORT = ROOT / "reports/native_family_coverage_d06"
ART = ROOT / "artifacts"
OLD = ("inpriora_2048", "predictlm_2048", "predictlm_full")
FAMILIES = {
    "Inpriora": ["inpriora_full"],
    "FlexTab_tree": ["flex_full_tree"],
    "ICED": ["iced_4", "iced_15", "iced_joint"],
}
NAMES = (*OLD, *(name for group in FAMILIES.values() for name in group))
ICED = ROOT / "reports/iced_density_d06"
FLEX = ROOT / "reports/flextab_full_readout_d06"


def read_fold(tag, ids, y, hashes, retained):
    t, q, s, source = small.design(tag, ids, y)
    support = {}
    assert not set(ids[t].astype("U4")).intersection(ids[q].astype("U4"))

    def file_hash(path):
        key = str(path.relative_to(ROOT))
        hashes[key] = sha256(path)
        return hashes[key]

    for family in ("inpriora", "predictlm"):
        path = small.OUT / f"{family}_{tag}.npz"
        with np.load(path) as z:
            for key, value in [("t", t), ("s", s), ("q", q), ("ids", ids[q]), ("labels", y[s]),
                               ("protocol", sha256(small.REPORT / "protocol.json")), ("source", sha256(source))]:
                np.testing.assert_array_equal(z[key], value)
            assert z["batch_error"] < 2e-4
            support[family + "_2048"] = z["p"]
        file_hash(path)
        support[family + "_full"] = full.load(family, tag, ids, y)
        file_hash(full.OUT / f"{family}_{tag}.npz")

    path = ART / FLEX.name / f"{tag}_predictions.npz"
    assert file_hash(path) == json.loads((FLEX / f"{tag}_readout.json").read_text())["sha256"]
    with np.load(path) as z:
        for key, value in [("t", t), ("q", q), ("ids", ids[q]), ("support_labels", y[z["s"]]),
                           ("scopes", ["support", "all_training"]), ("arms", ["raw", "semantic", "shuffled"]),
                           ("protocol", sha256(FLEX / "protocol.json")), ("encoder", sha256(FLEX / f"{tag}_encoder.json"))]:
            np.testing.assert_array_equal(z[key], value)
        support["flex_full_tree"] = z["p"][1, 1]

    energy = {}
    for name, relative in (("iced_4", ""), ("iced_15", "manifest15"), ("h", "blocks/h"),
                           ("hr", "blocks/hr"), ("hb", "blocks/hb")):
        path = ART / ICED.name / relative / f"{tag}_calibrated.npz"
        assert file_hash(path) == retained[str(path.relative_to(ROOT))]["sha256"]
        directory = relative.split("/")[0]
        with np.load(path) as z:
            for key, value in [("q", q), ("t", t), ("ids", ids[q]), ("labels", y[z["s"]]),
                               ("protocol", sha256(ICED / directory / "crossfit_protocol.json"))]:
                np.testing.assert_array_equal(z[key], value)
            assert np.isin(z["cal"], t).all() and np.isin(z["s"], t).all()
            assert not np.intersect1d(ids[z["cal"]].astype("U4"), ids[z["s"]].astype("U4")).size
            if name == "iced_4":
                cal, train_support = z["cal"], z["s"]
            np.testing.assert_array_equal(z["cal"], cal)
            np.testing.assert_array_equal(z["s"], train_support)
            fit = json.loads(z["calibration"].item())[0]
            pair = z["energy"][0, len(cal):].astype(np.float64)
            delta = pair[:, 1] - pair[:, 0]
            prob = expit(fit["bias"] + fit["slope"] * (delta - fit["mean"]) / fit["sd"])
            np.testing.assert_array_equal(prob, z["p"][0])
            energy[name] = prob
    support.update(iced_4=energy["iced_4"], iced_15=energy["iced_15"],
                   iced_joint=expit(logit(energy["hr"]) + logit(energy["hb"]) - logit(energy["h"])))
    for p in support.values():
        assert p.shape == (len(q),) and np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    return t, q, support


def subgroups(ids, rows):
    columns = ["PassengerId", "HomePlanet", "CryoSleep", *FEES]
    frame = pd.concat([pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=columns)
                       for part in ("train", "test")], ignore_index=True)
    np.testing.assert_array_equal(frame.PassengerId, ids)
    solo = frame.groupby(frame.PassengerId.str[:4]).PassengerId.transform("size").to_numpy()[rows] == 1
    frame = frame.iloc[rows]
    bills = frame[FEES].to_numpy()
    complete = np.isfinite(bills).all(axis=1)
    retail = bills[:, [1, 2]].sum(axis=1)
    personal = bills[:, [0, 3, 4]].sum(axis=1)
    earth_cryo = (frame.HomePlanet.eq("Earth") & frame.CryoSleep.eq(True)).to_numpy()
    return {"complete_mixed_solo": solo & complete & (personal > 0) & (retail > 0),
            "zero_cryo_earth": complete & (personal + retail == 0) & earth_cryo,
            "earth_cryo": earth_cryo}


def counts(mask, dissent, wrong):
    bad = int((mask & wrong).sum())
    good = int((mask & ~wrong).sum())
    fixes = int((mask & wrong & dissent).sum())
    harms = int((mask & ~wrong & dissent).sum())
    return {"old_wrong": bad, "old_correct": good, "fixes": fixes, "harms": harms,
            "fix_rate": fixes / bad if bad else None, "harm_rate": harms / good if good else None,
            "correct_share_of_dissents": fixes / (fixes + harms) if fixes + harms else None}


def audit():
    frozen, held, vote, eligible = remaining_cohort()
    prior_file = ROOT / "reports/gradient_context_d06/coverage.json"
    assert frozen == json.loads(prior_file.read_text())
    ids, y, _, known, later = load_members()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    assert len(rows) == len(np.unique(held)) == 8532
    truth = y[rows]
    wrong = vote != truth
    assert ((eligible & wrong).sum(), (eligible & ~wrong).sum()) == (138, 2681)
    retained = json.loads((ICED / "retired_weights_d06.json").read_text())["retained_prediction_files"]
    folds = np.full(len(rows), -1)
    probabilities = {name: np.full(len(rows), np.nan) for name in NAMES}
    hashes, sizes = {}, {}
    for i in range(5):
        t, q, packet = read_fold(f"fold{i}", ids, y, hashes, retained)
        positions = np.searchsorted(rows, q)
        np.testing.assert_array_equal(rows[positions], q)
        assert len(np.unique(q)) == len(q) and np.all(folds[positions] == -1)
        folds[positions] = i
        sizes[f"fold{i}"] = {"held": len(q), "full_training": len(t), "single_support": 2048}
        for name in NAMES:
            probabilities[name][positions] = packet[name]
    assert np.all(folds >= 0) and all(np.isfinite(v).all() for v in probabilities.values())
    dissent = {name: (p >= .5) != vote for name, p in probabilities.items()}
    assert all(not (eligible & dissent[name]).any() for name in OLD)
    signals = {f: np.logical_or.reduce([dissent[n] for n in members]) for f, members in FAMILIES.items()}
    iced_votes = np.sum([dissent[name] for name in FAMILIES["ICED"]], axis=0)
    n = np.sum(list(signals.values()), axis=0)
    patterns = {"any_new_family": n >= 1, "at_least_two_families": n >= 2,
                **{f"exactly_{k}_families": n == k for k in range(4)}}
    patterns["at_least_two_iced_configurations"] = iced_votes >= 2
    patterns["all_three_iced_configurations"] = iced_votes == 3
    for family, val in signals.items():
        patterns[f"only_{family}"] = val & (n == 1)
    for i, (left, first) in enumerate(signals.items()):
        for right, second in list(signals.items())[i + 1:]:
            patterns[f"both_{left}_{right}"] = first & second
    # Distinct persons with an objection after previous dedicated ICED audits.
    iced_previous = dissent["iced_4"] | dissent["iced_15"]
    patterns["iced_joint_beyond_four_and_fifteen"] = dissent["iced_joint"] & ~iced_previous
    patterns["inpriora_or_flex_beyond_all_iced"] = (signals["Inpriora"] | signals["FlexTab_tree"]) & ~signals["ICED"]
    masks = {"all": np.ones(len(rows), bool), "later": later[rows], **subgroups(ids, rows),
             **{f"fold{k}": folds == k for k in range(5)}}
    for name in ("complete_mixed_solo", "zero_cryo_earth"):
        previous = frozen["remaining"][name]
        mask = masks[name] & eligible
        assert int(mask.sum()) == previous["all_agree_rows"] and int((mask & wrong).sum()) == previous["wrong"]
    results = {}
    for name, mask in masks.items():
        scope = mask & eligible
        results[name] = {
            "all_held_before_cohort_filter": int(mask.sum()),
            "old_false_negative": int((scope & wrong & (truth == 1)).sum()),
            "old_false_positive": int((scope & wrong & (truth == 0)).sum()),
            "per_native": {m: counts(scope, d, wrong) for m, d in dissent.items()},
            "per_family": {m: counts(scope, d, wrong) for m, d in signals.items()},
            "person_overlap": {m: counts(scope, d, wrong) for m, d in patterns.items()},
        }
    iced_prior = json.loads((ICED / "blocks/results.json").read_text())["prior_consensus"]["real"]
    for m, key in (("iced_4", "four_variables"), ("iced_15", "manifest15"), ("iced_joint", "joint")):
        got = results["all"]["per_native"][m]
        original = iced_prior[key + "_native"]
        assert (got["fixes"], got["harms"]) == (original["fixes"], original["harms"])
    return {
        "frozen_cohort_report": str(prior_file.relative_to(ROOT)), "baseline_sha256": sha256(prior_file),
        "counted_families": FAMILIES, "already_in_baseline": list(OLD),
        "fold_sizes": sizes, "native_correct_all_8532": {
            name: int(((p >= .5) == truth).sum()) for name, p in probabilities.items()},
        "units": "Passenger once per scope and family. ICED family dissents if any of the three prespecified genuine native recipes dissents. Coverage only, not blend performance.",
        "groups": results, "sha256": hashes,
    }


if __name__ == "__main__":
    with threadpool_limits(1):
        report = audit()
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    for name, section in report["groups"].items():
        stats = section["person_overlap"]["any_new_family"]
        print(name, stats["old_wrong"], stats["old_correct"], stats["fixes"], stats["harms"], flush=True)
