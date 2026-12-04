"""Compare error coverage of the scored releases with the underlying model families."""
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, representation_contexts


def panels(ids, y, champ, known):
    n = len(y)
    historic = ROOT/"reports/error_coverage_d02"
    previous = pd.read_csv(historic/"passenger_coverage.csv.gz")
    np.testing.assert_array_equal(previous.PassengerId, ids[:n][known])
    np.testing.assert_array_equal(previous.y, y[known])
    catalog = json.loads((historic/"audit.json").read_text())
    history_names = ["old_anchor", *(v for rows in catalog["included"].values() for v in rows)]
    old_votes = previous[history_names].to_numpy(bool)
    np.testing.assert_array_equal(np.all(old_votes != y[known,None], axis=1), previous.all_wrong)
    new = {}
    with np.load(ART/"frozen_queue_comparison_d03/aligned.npz") as queue:
        np.testing.assert_array_equal(queue["oof_ids"], ids[:n][known])
        np.testing.assert_array_equal(queue["oof_y"], y[known])
        for i, name in enumerate(queue["names"]):
            new[str(name)] = queue["oof_probability"][:,i]
    new["champion_59326492"] = champ[:n][known]
    extra = {}
    def put(name, q, p):
        if name not in extra:
            extra[name] = np.full(n, np.nan)
        assert np.isnan(extra[name][q]).all() and np.isfinite(p).all()
        extra[name][q] = p

    for k, (q, ordinary, local) in enumerate(representation_contexts(ids, n, known)):
        if k == 5:
            break
        tag = f"fold{k}"
        put("tabicl4_global", q, ordinary)
        put("tabicl4_local", q, local)
        with np.load(ART/"tababax_probe_d03"/f"{tag}_tababax_8.npz") as a, np.load(
                ART/"tabicl_binary_reg_d04"/f"{tag}.npz") as r:
            for f in (a, r):
                np.testing.assert_array_equal(f["query_ids"], ids[q])
                np.testing.assert_array_equal(f["query"], q)
            np.testing.assert_array_equal(a["support"], r["support"])
            put("tababax8", q, a["p"])
            put("tabicl_binary_reg_mean", q, r["raw_mean"])
            put("tabicl_binary_reg_cdf", q, r["upper_mass"])
            put("regression_release_59327876", q,
                replay(champ[q], np.clip(ordinary,.001,.999), np.clip(r["raw_mean"],.001,.999), .5, 1e-7))
        for c in range(6):
            for key, folder, source in (
                    ("causilo8_local", "causilo_eight_context_members_d03", "causilo_four_member_context_d02"),
                    ("tabicl8_local", "tabicl_learned_eight_d04", "tabicl_row_representation_d03")):
                file = f"{tag}_cluster{c}.npz"
                original = ART/source/file
                with np.load(ART/folder/file) as z, np.load(original) as prev:
                    assert z["source_sha256"].item() == sha256(original)
                    qq = z["q"]
                    np.testing.assert_array_equal(qq, prev["query"])
                    np.testing.assert_array_equal(z["ids"], ids[qq])
                    assert np.isin(qq, q).all()
                    put(key, qq, z["p"])
    for name, v in extra.items():
        np.testing.assert_array_equal(np.isfinite(v), known)
        new[name] = v[known]
    return previous, old_votes, new


def main():
    ids, y, champ, known, later = load_crossed_region()
    frame, old, new = panels(ids, y, champ, known)
    names = list(new)
    votes = np.column_stack([new[n] >= .5 for n in names])
    y = y[known]
    current = new["champion_59326492"] >= .5
    all_old_wrong = (old != y[:,None]).all(1)
    all_wrong = all_old_wrong & (votes != y[:,None]).all(1)
    assert np.all(~all_wrong | (current != y))
    just_new = all_old_wrong[:,None] & (votes == y[:,None])
    # Among previously unanimous passengers, measure the benefit and collateral
    # cost of applying new dissenters without inspecting those passengers' labels.
    old_agree = (old == old[:,[0]]).all(1)
    old_decision = old[:,0]
    dissent = votes != old_decision[:,None]
    official = json.loads((ROOT/"reports/rank_first/official.json").read_text())
    leaderboard = official["leaders"][0]["score"]
    def count(mask):
        assert mask.any()
        return dict(rows=int(mask.sum()), current_errors=int(((current!=y)&mask).sum()),
                    previous_unanimous_errors=int((all_old_wrong & mask).sum()),
                    repaired_by_at_least_one_new_model=int((just_new.any(1) & mask).sum()),
                    remaining_unanimous_errors=int((all_wrong & mask).sum()),
                    all_model_oracle_correct=int((~all_wrong & mask).sum()),
                    true_labels_required_for_oracle=True)
    report = dict(reference=59326492, scope="The new model predictions use the five held-booking folds. Older action rules used different historical splits and these labels have repeatedly informed research. Oracle counts measure retrospective coverage of this finite panel on labeled data. The correction for each dissenting model uses its binary decision on all old-unanimous rows regardless of truth.",
                  earlier_forecasts=int(old.shape[1]), added_forecasts=names,
                  local_reference_rate=leaderboard, leaderboard_as_of=official["observed_at"],
                  local_mistakes_allowed_at_leader_rate=len(y)-math.ceil(leaderboard*len(y)),
                  overall=count(np.ones(len(y), bool)), later=count(later[known]), by_cohort={}, dissent={})
    union = old_agree & dissent.any(1)
    report["switch_on_any_new_dissent"] = dict(correct_switches=int((union & (old_decision!=y)).sum()),
                                              harmful_switches=int((union & (old_decision==y)).sum()))
    report["extra_local_repairs_required_even_with_oracle"] = max(
        0, int(all_wrong.sum()) - report["local_mistakes_allowed_at_leader_rate"])
    for name in frame.cohort.unique():
        report["by_cohort"][name] = count(frame.cohort.to_numpy()==name)
    for i, name in enumerate(names):
        m = old_agree & dissent[:,i]
        report["dissent"][name] = dict(passengers=int(m.sum()), correct_switches=int((m & (old_decision!=y)).sum()),
                                      harmful_switches=int((m & (old_decision==y)).sum()),
                                      sole_correct_among_all=int((just_new[:,i] & (just_new.sum(1)==1)).sum()))
    assert sum(s["remaining_unanimous_errors"] for s in report["by_cohort"].values()) == int(all_wrong.sum())
    final = ROOT/"reports/error_coverage_d04"
    final.mkdir(exist_ok=True)
    (final/"results.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report["overall"], report["local_mistakes_allowed_at_leader_rate"], flush=True)


if __name__ == "__main__":
    main()
