"""Cross the scored eight-member Causilo and four-view TabICL regional changes."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import (ART, load_eight_region, load_four_member, load_representation,
                                      representation_contexts, verified_packet)

VERSION = "rank_first_eight_region_plus_tabicl_representation"


def main():
    ids, y, reference, known, later = load_eight_region()
    n = len(y)
    _, _, four, _, _ = load_four_member()
    _, _, tabicl, _, _ = load_representation()
    packet, _ = verified_packet("proposal_rank_first_tabicl_row_representation", "prediction_packet.npz",
                                "59298023", "0.83376")
    with np.load(packet) as z:
        weight, clip = float(z["weight"]), float(z["clip"])
    p = np.full(len(ids), np.nan)
    report = dict(reference=59325896, independent_release=59298023, common_parent=59260190,
                  method="Retain the actual eight-member regional replacement and apply the previously "
                         "scored fixed TabICL representation contrast with the same weight and clipping.",
                  weight=weight, clip=clip, folds={})
    for k,(q, ordinary, learned) in enumerate(representation_contexts(ids,n,known)):
        np.testing.assert_array_equal(replay(four[q],ordinary,learned,weight,clip), tabicl[q])
        p[q] = replay(reference[q],ordinary,learned,weight,clip)
        if k < 5:
            report["folds"][k] = comparison(y[q], reference[q], p[q])
        else:
            np.testing.assert_array_equal(q, np.arange(n,len(ids)))
            test_ordinary, test_learned = ordinary, learned
    for scope, m in (("all", known), ("later", later)):
        report[scope] = {name: comparison(y[m], base[:n][m], p[:n][m])
                         for name,base in (("region",reference), ("tabicl",tabicl), ("four_member",four))}
    report["eligible"] = all(report["all"][key]["net"] > 0 for key in ("region", "tabicl"))
    report["test_changes_vs_region"] = int(((reference[n:]>=.5)!=(p[n:]>=.5)).sum())
    out = ROOT/"reports"/"causilo_regional_background_d04"
    out.mkdir(exist_ok=True)
    (out/"cross_representation.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report["eligible"], [report["all"][key]["net"] for key in ("region","tabicl")],
          report["test_changes_vs_region"])
    if report["eligible"]:
        freeze(ids[n:], reference[n:], test_ordinary, test_learned, p[n:], report,
               version=VERSION, weight=weight, clip=clip)


if __name__ == "__main__":
    main()
