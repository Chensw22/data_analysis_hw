"""Measure FlexTab votes on the previously fixed unanimous cohort, after training only."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.coverage import remaining
from experiments.causilo_joint_4096_d05 import coverage_d06 as recent
from experiments.flextab_d06.evaluate import REPORT, load_members, comparison, read, recipes, MODES
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256


def main():
    previous, held, vote, eligible = remaining()
    ids, y, members, known, late = load_members()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    avg = members[:,rows].mean(0)
    truth = y[rows]
    wrong = vote != truth
    assert int((eligible & wrong).sum()) == previous["remaining"] == 145
    np.testing.assert_array_equal(vote[eligible], (avg >= .5)[eligible])
    latest = json.loads((recent.REPORT / "coverage.json").read_text())
    pool_hashes = json.loads((recent.REPORT / "results.json").read_text())["inputs"]
    comb_hashes = json.loads((recent.comb.REPORT / "retired_weight.json").read_text())["preserved"]
    earlier_dissent = np.zeros(len(rows), bool)
    p = np.full((3, len(rows)), np.nan)
    baseline = np.full(len(rows), np.nan)
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        qi, b, native = read(tag, ids, y)
        np.testing.assert_array_equal(q, qi)
        pos = np.searchsorted(rows, q)
        np.testing.assert_array_equal(rows[pos], q)
        p[:,pos] = recipes(members[:,q], b, native)
        baseline[pos] = b
        alternatives, _ = recent.read(tag, t, q, ids, y, pool_hashes[tag], comb_hashes)
        earlier_dissent[pos] = ((np.stack(list(alternatives.values())) >= .5) != vote[pos]).any(0)
    assert np.isfinite(p).all() and np.isfinite(baseline).all()
    assert recent.counts(earlier_dissent & eligible, wrong) == latest["native"]["any_native"]
    report = dict(previous_source=sha256(ROOT / "reports/author_ensemble_forecasts_d05/coverage.json"),
                  subsequent_source=sha256(recent.REPORT / "coverage.json"),
                  scope="Post-training audit; all previous unanimous rows and the surviving portion after "
                        "the seventeen native forecasts in the December 6 coverage report.",
                  unanimous_wrong=int((eligible & wrong).sum()), unanimous_correct=int((eligible & ~wrong).sum()))
    for group, mask in (("previous_unanimous", eligible), ("after_december_6_native", eligible & ~earlier_dissent)):
        report[group] = {}
        for name, h in zip(MODES, p, strict=True):
            dissent = (h >= .5) != vote
            report[group][name] = recent.counts(dissent & mask, wrong)
    for scope, select in (("overall", np.ones(len(rows), bool)), ("later", late[rows])):
        report[scope] = dict(
            versus_four_way_mean=comparison(truth[select], avg[select], p[0,select]),
            versus_same_support_tabicl=comparison(truth[select], baseline[select], p[0,select]))
    recorded = json.loads((REPORT / "results.json").read_text())
    for scope in ("overall", "later"):
        assert report[scope]["versus_four_way_mean"] == recorded[scope]["native"]["real"]
        assert report[scope]["versus_same_support_tabicl"] == recorded[scope]["native_vs_tabicl"]
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["previous_unanimous"]["native"], report["after_december_6_native"]["native"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
