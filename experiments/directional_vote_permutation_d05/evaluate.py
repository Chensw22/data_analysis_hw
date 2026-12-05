"""Compare conditional permutation evidence against its radial-only baseline in both partitions."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.directional_vote_permutation_d05.run import OUT, REPORT, data, odds
from experiments.independent_booking_partition_d05.compare import compare
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_regional_background_d04.run import freeze
from kaggle_workflow import sha256
from scored_context_incumbent import load_booking_conformity

METHODS = ("combined", "unit", "scaled")


def read(tag, ids, y, t, q):
    t0, q0, _, donor, cal, fit, _, _, source = data(tag, ids, y)
    np.testing.assert_array_equal(t0, t)
    np.testing.assert_array_equal(q0, q)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("donor", ids[donor]),
            ("cal", ids[cal]),
            ("fit", ids[fit]),
            ("source", source),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        p = z["p"]
    assert p.shape == (2, 2, 3, len(q)) and ((p > 0) & (p < 1)).all()
    arms = odds(p).mean(0)
    v = expit(np.concatenate([arms.mean(0, keepdims=True), arms]))
    return v[:, 0], v[:, 1:]


def main():
    ids, y, parent, known, late = load_booking_conformity()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"))
    for name, mode in (("historical", False), ("repartitioned", True)):
        report[name] = compare(ids, y, parent, known, late, read, METHODS, mode)

    def scores(v):
        a, b = [m["transfer"]["net"] for m in v["overall"]["combined"].values()]
        return a, b

    a, b = scores(report["historical"])
    c, d = scores(report["repartitioned"])
    l = report["historical"]["later"]["combined"]["real"]["transfer"]["net"]
    x = report["historical"]["overall"]["combined"]["real"]["native"]
    report["eligible"] = bool(
        a > max(0, b)
        and c > max(0, d)
        and l >= 0
        and (x["net"] > 0 or x["after_log_loss"] < x["before_log_loss"])
    )
    if report["eligible"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        old, new = read("full", ids, y, np.arange(len(y)), q)
        p = replay(parent[q], old[0], new[0, 0], 0.25, 1e-7)
        report["changed"] = int(((p >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            old[0],
            new[0, 0],
            p,
            report,
            version="rank_first_directional_permutation_vote",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(a, b, c, d, l, x["net"], report["eligible"])


if __name__ == "__main__":
    main()
