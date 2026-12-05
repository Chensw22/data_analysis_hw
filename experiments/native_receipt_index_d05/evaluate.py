"""Audit the ordinary and rotated support columns for two native classifiers."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.receipt_index_directions_d05.run import teacher, get_rows, roster, odds
from experiments.independent_booking_partition_d05.compare import compare
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "native_receipt_index_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("combined", "context", "tree")


def read(tag, ids, y, t, q):
    t0, q0 = get_rows(tag)
    np.testing.assert_array_equal(t0, t)
    np.testing.assert_array_equal(q0, q)
    p, hashes = teacher(tag, ids, t, q)
    src = (
        ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        if tag.startswith("alt")
        else ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    )
    with np.load(src) as z:
        s = z["anchor"]
    _, _, scope = roster(ids)
    g = ids.astype("U4")
    disc = t[scope[t] & ~np.isin(g[t], g[s])]
    with np.load(OUT / f"{tag}.npz") as z:
        for k, val in (
            ("t", t),
            ("q", q),
            ("ix", q[scope[q]]),
            ("s", s),
            ("disc", disc),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("support", ids[s]),
            ("source", np.append(hashes, sha256(src))),
            ("teacher", p[len(t) :]),
        ):
            np.testing.assert_array_equal(z[k], val)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        preds = z["p"].swapaxes(0, 1)
        assert np.isfinite(z["projection"]).all()
    assert preds.shape == (2, 3, int(scope[q].sum())) and ((preds > 0) & (preds < 1)).all()
    avg = expit(odds(preds).mean(0))
    output = np.broadcast_to(p[len(t) :], (3, 3, len(q))).copy()
    output[:, :, scope[q]] = np.concatenate([avg[None], preds])
    return output[:, 0], output[:, 1:]


def main():
    ids, y, parent, known, late = load_booking_conformity()
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"))
    r = compare(ids, y, parent, known, late, read, METHODS)
    report["historical"] = r
    real, sham = r["overall"]["combined"].values()
    later = r["later"]["combined"]["real"]["transfer"]["net"]
    quality = real["native"]
    report["repeat"] = bool(
        real["transfer"]["net"] > max(0, sham["transfer"]["net"])
        and later >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    report["eligible"] = False
    if all((OUT / f"alt{k}.npz").exists() for k in range(5)):
        a = compare(ids, y, parent, known, late, read, METHODS, True)
        report["repartitioned"] = a
        best, null = a["overall"]["combined"].values()
        report["eligible"] = bool(
            report["repeat"] and best["transfer"]["net"] > max(0, null["transfer"]["net"])
        )
    if report["eligible"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        before, after = read("full", ids, y, np.arange(len(y)), q)
        result = replay(parent[q], before[0], after[0, 0], 0.25, 1e-7)
        report["changed"] = int(((result >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            before[0],
            after[0, 0],
            result,
            report,
            version="rank_first_native_receipt_directions",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        real["transfer"]["net"],
        sham["transfer"]["net"],
        later,
        quality["net"],
        report["repeat"],
        report["eligible"],
    )


if __name__ == "__main__":
    main()
