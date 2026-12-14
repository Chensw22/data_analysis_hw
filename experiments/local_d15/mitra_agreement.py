"""Measure contact between a matched v96 replay and the historical incumbent."""

import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from threadpoolctl import threadpool_limits

from experiments.local_d15 import mitra_folds as mf, vote_substitution as vs

cv = vs.fr.cv
ARMS = ("main", "without_three_votes", "mitra_only")


def original(ids):
    name = "proposal_online_first_counts15"
    path = mf.ART / name / "submission.csv"
    meta = json.loads((mf.ROOT / "reports" / name / "manifest.json").read_text())
    assert meta["sha256"] == cv.b.sha256(path)
    frame = pd.read_csv(path)
    mf.equal(ids, frame.PassengerId)
    assert frame.Transported.dtype == bool
    return frame.Transported.to_numpy()


def conditions(eligible, change):
    assert change.shape[0] == 6
    support = change[:5].sum(0) >= 3
    return (eligible[0] & support, eligible[0], eligible[-1]), change[5]


def check_test(args, cell):
    mask, votes, actual, _, _ = vs.full(*args, cell, extra_vote=original)
    eligible, oppose = conditions(mask, votes)
    for e, m, n in zip(eligible[1:], [51, 143], [32, 111], strict=True):
        mf.equal((e & oppose).sum(), m)
        mf.equal((e & oppose & actual).sum(), n)
    return eligible, oppose, actual


def limits(fixed, harmed, overlap, size):
    # With a retention fraction r, at worst delete all possible correct changes first.
    low = float(binomtest(overlap, size).proportion_ci(confidence_level=0.95, method="wilson").low)

    def lower(r):
        kept = r * (fixed + harmed)
        return kept - 2 * min(harmed, kept)

    r = overlap / size
    return dict(fraction=r, wilson_lower=low, lower_at_fraction=lower(r), lower_at_wilson=lower(low))


def screen(primary):
    return (
        primary["interval"][0] > 0
        and sum(x >= 0 for x in primary["by_fold"]) >= 4
        and primary["sensitivity"]["lower_at_wilson"] > 0
    )


def run():
    args = cv.b.load_manifest()
    x, y, g, ids = args
    assert "Transported" not in x
    cell = cv.at.profiles(x, g)[0]
    test, sub, actual = check_test(args, cell)
    folds, correct, groups, held, proxies = vs.held_out(*args, cell, extra_vote=mf.forecasts)
    previous = json.loads((cv.REPORT / "vote_substitution.json").read_text())["rules"]["both"]
    for key, old in zip(vs.NAMES, proxies[:5], strict=True):
        s = previous["proxies"][key]
        delta = (old & held[0]) * np.where(correct, 1, -1)
        mf.equal(np.bincount(folds, weights=delta), s["by_fold"])
    dev, against = conditions(held, proxies)
    rows = {}
    for k, d, t in zip(ARMS, dev, test, strict=True):
        r = vs.stats(folds, groups, correct, d & against, t & actual, t & sub)
        r["test_before_filter"] = int((t & actual).sum())
        r["test_bookings"] = len(np.unique(g[len(y) :][t & actual & sub]))
        r["sensitivity"] = limits(r["fixed"], r["harmed"], r["overlap"], r["test_proxy"])
        r["development_bookings"] = len(np.unique(groups[d & against]))
        print(k, r, flush=True)
        rows[k] = r
    report = dict(
        protocol=mf.PROTOCOL,
        train_sha256=mf.SHA,
        fold_cache_sha256=[cv.b.sha256(mf.OUT / f"fold{k}.npz") for k in range(5)],
        coverage=len(folds),
        bootstrap_orders=10000,
        local_review=screen(rows["main"]),
        results=rows,
        limits="Exploratory. The same development orders informed earlier work. v96 is the original base, not the full historical vote. Wilson limit is a stress scenario for the survival of proposed flips. It is not a confidence bound on test accuracy. No leaderboard scores or test outcomes used.",
    )
    (cv.REPORT / "mitra_agreement.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
