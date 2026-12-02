"""Produce the separately requested exploratory full fit after the fixed gate failed."""
import json
from pathlib import Path
import sys

import numpy as np
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from experiments.causilo_four_member_context_d02 import run as original

VERSION = "rank_first_four_member_cluster_exploratory"


def main():
    x, y, group, ids = original.load_manifest()
    source_ids, source_y, current, known, _ = original.load_cluster()
    np.testing.assert_array_equal(ids,source_ids)
    np.testing.assert_array_equal(y,source_y)
    source = json.loads(original.REPORT.read_text())
    assert source["reference"] == "59258194" and source["status"] == "complete"
    aggregate = source["evaluated"]["all"]["replacement_vs_59258194"]
    assert (aggregate["rows"],aggregate["fixed"],aggregate["damaged"]) == (int(known.sum()),26,14)
    improved = sum(f["replacement_vs_59258194"]["net"]>0 for f in source["folds"].values())
    assert improved == 2 and source["evaluated"]["later"]["replacement_vs_59258194"]["net"] == 0
    notes = dict(
        exploratory_full_fit=True, original_confirmation_passed=False,
        original_confirmation=source["release"], folds_with_positive_net=improved,
        selection_basis="Exploratory post-validation export after a paired gain of 12 on 8532 passengers and a gain of 93 for four-member retrieval over the ordinary four-member predictor. Two of five folds improved; three were required.",
        export_script_sha256=original.sha256(Path(__file__)))
    original.freeze(x,group,ids,y,current,source,version=VERSION,selection_notes=notes)


if __name__ == "__main__":
    torch.set_num_threads(3)
    with threadpool_limits(3):
        main()
