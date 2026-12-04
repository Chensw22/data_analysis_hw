"""Hold the learned regional votes fixed, changing only their ordinary control."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_crossed_region, load_eight_region, representation_contexts


def main(learned_eight=False):
    ids, y, champion, known, late = load_crossed_region()
    _,_,base,_,_ = load_eight_region()
    n = len(y)
    proposed = np.full(len(ids), np.nan)
    regional_only = np.full(len(ids), np.nan)
    report = dict(reference=59326492, folds={}, method="Keep Causilo and all learned TabICL experts fixed. "
                  "Replace the four-view ordinary TabICL denominator with eight views on the same support.")
    for k, (q, four, learned) in enumerate(representation_contexts(ids, n, known)):
        tag = f"fold{k}" if k<5 else "full"
        source = ART / "tabicl_cluster_context_d02" / f"{tag}_ordinary.npz"
        with np.load(ART / "tabicl_eight_view_d03" / source.name) as native:
            assert native["source_hash"].item()==sha256(source) and native["members"].item()==8
            np.testing.assert_array_equal(native["query"],q)
            eight = native["p"]
        np.testing.assert_array_equal(replay(base[q],four,learned,.5,1e-7),champion[q])
        if learned_eight:
            from experiments.tabicl_learned_eight_d04.run import OUT, fold
            assert all((OUT/f"{tag}_cluster{c}.npz").is_file() for c in range(6))
            checked, baseline_control, learned, updated = fold(tag,ids,y,base,champion)
            np.testing.assert_array_equal(checked,q)
            np.testing.assert_array_equal(baseline_control,four)
            regional_only[q] = updated
        proposed[q] = replay(base[q],eight,learned,.5,1e-7)
        if k<5:
            report["folds"][k]=comparison(y[q],champion[q],proposed[q])
    np.testing.assert_array_equal(q,np.arange(n,len(ids)))
    for name,m in (("all",known),("later",late)):
        report[name]=comparison(y[m],champion[:n][m],proposed[:n][m])
    report["eligible"] = report["all"]["net"]>0 and sum(f["net"]>0 for f in report["folds"].values())>=3
    if learned_eight:
        report["method"] = "Keep the original learned supports and use eight views for both regional and ordinary TabICL probabilities."
        report["vs_eight_regions_alone"] = comparison(y[known],regional_only[:n][known],proposed[:n][known])
        report["eligible"] &= report["vs_eight_regions_alone"]["net"]>0
    report["changed_vs_59326492"] = int(((champion[q]>=.5)!=(proposed[q]>=.5)).sum())
    out=ROOT/"reports/tabicl_learned_eight_d04"
    out.mkdir(exist_ok=True)
    filename = "both_eight.json" if learned_eight else "ordinary.json"
    (out/filename).write_text(json.dumps(report,indent=2)+"\n")
    print(report["all"]["net"],report["later"]["net"],report["eligible"],report["changed_vs_59326492"])
    if report["eligible"]:
        version = "rank_first_eight_both_learned_tabicl" if learned_eight else "rank_first_eight_tabicl_ordinary"
        freeze(ids[q],base[q],eight,learned,proposed[q],report,version=version)


if __name__ == "__main__":
    main(learned_eight=sys.argv[1:] == ["--both-eight"])
