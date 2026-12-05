"""Evaluate the incremental contribution of oblique receipt curves in both outer designs."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_index_directions_d05.run import OUT, REPORT, teacher, roster, get_rows, odds
from experiments.independent_booking_partition_d05.compare import compare
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import load_booking_conformity
from kaggle_workflow import sha256

METHODS = ("combined", "rank", "log")


def read(tag, ids, y, t, q):
    a, b = get_rows(tag)
    np.testing.assert_array_equal(a, t)
    np.testing.assert_array_equal(b, q)
    raw, source = teacher(tag, ids, t, q)
    _, _, scope = roster(ids)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("ix", q[scope[q]]),
            ("labels", y[t]),
            ("source", source),
            ("teacher", raw[len(t) :]),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        banks = [z["bank0"], z["bank1"]]
        np.testing.assert_array_equal(np.sort(np.r_[*banks]), t[scope[t]])
        assert not np.intersect1d(ids[banks[0]].astype("U4"), ids[banks[1]].astype("U4")).size
        p = z["p"]
    avg = odds(p).mean(0)
    arms = expit(np.concatenate([avg.mean(0, keepdims=True), avg]))
    v = np.broadcast_to(raw[len(t) :], (3, 3, len(q))).copy()
    v[:, :, scope[q]] = arms
    return v[:, 0], v[:, 1:]


def main():
    ids, y, parent, known, late = load_booking_conformity()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"))
    _, _, scope = roster(ids)
    report["eligible_rows"] = {
        "original": int((scope[: len(y)] & known).sum()),
        "alternate": int(scope[: len(y)].sum()),
        "test": int(scope[len(y) :].sum()),
    }
    for name, mode in (("historical", False), ("repartitioned", True)):
        report[name] = compare(ids, y, parent, known, late, read, METHODS, mode)

    def gain(tag):
        return [v["transfer"]["net"] for v in report[tag]["overall"]["combined"].values()]

    a, b = gain("historical")
    c, d = gain("repartitioned")
    l = report["historical"]["later"]["combined"]["real"]["transfer"]["net"]
    quality = report["historical"]["overall"]["combined"]["real"]["native"]
    report["eligible"] = bool(
        a > max(0, b)
        and c > max(0, d)
        and l >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["eligible"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        lo, hi = read("full", ids, y, np.arange(len(y)), q)
        new = replay(parent[q], lo[0], hi[0, 0], 0.25, 1e-7)
        report["changed"] = int(((new >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            lo[0],
            hi[0, 0],
            new,
            report,
            version="rank_first_receipt_index_directions",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(a, b, c, d, l, quality["net"], report["eligible"])


if __name__ == "__main__":
    main()
