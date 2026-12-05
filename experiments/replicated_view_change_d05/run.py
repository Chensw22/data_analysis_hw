"""Test whether extra ensemble views have a reproducible regional effect in two geometries."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/replicated_view_change_d05"


def odds(p):
    return logit(p.clip(1e-7, 1 - 1e-7))


def raw_file(name, ids, y, groups):
    source = ART / "tabicl_cluster_context_d02" / name
    with np.load(source) as z:
        q, t = z["ask"], z["support"]
        np.testing.assert_array_equal(ids[q], z["query_ids"])
        np.testing.assert_array_equal(ids[t], z["support_ids"])
        np.testing.assert_array_equal(y[t], z["support_labels"])
        assert len(t) == 2048 and not set(groups[t]).intersection(groups[q])
    pred = []
    for count, folder in ((4, "tabicl_four_view_d03"), (8, "tabicl_eight_view_d03")):
        with np.load(ART / folder / name) as z:
            assert (
                z["source_hash"].item() == sha256(source)
                and (int(z["members"]) if "members" in z else 4) == count
            )
            np.testing.assert_array_equal(z["query"], q)
            pred.append(z["p"])
    return q, odds(pred[1]) - odds(pred[0])


def contrast(tag, ids, y, groups):
    q, ordinary = raw_file(f"{tag}_ordinary.npz", ids, y, groups)
    all_delta = np.full((2, len(q)), np.nan)
    for c in range(6):
        name = f"{tag}_cluster{c}.npz"
        query, raw = raw_file(name, ids, y, groups)
        source = ART / "tabicl_row_representation_d03" / name
        with np.load(source) as small, np.load(ART / "tabicl_learned_eight_d04" / name) as large:
            assert large["source_sha256"].item() == sha256(source)
            learned_q = small["query"]
            assert not set(groups[small["support"]]).intersection(groups[learned_q])
            np.testing.assert_array_equal(large["q"], learned_q)
            np.testing.assert_array_equal(large["ids"], ids[learned_q])
            learned = odds(large["p"]) - odds(small["p"])
        for i, (rows, delta) in enumerate(((query, raw), (learned_q, learned))):
            slot = np.searchsorted(q, rows)
            np.testing.assert_array_equal(q[slot], rows)
            assert np.isnan(all_delta[i, slot]).all()
            all_delta[i, slot] = delta - ordinary[slot]
    assert np.isfinite(all_delta).all()
    a, b = all_delta
    common = np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)
    return q, common, all_delta


def main():
    REPORT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    groups = np.array([i[:4] for i in ids])
    n = len(y)
    oof = np.full((4, n), np.nan)
    report = dict(
        reference=59376537,
        folds={},
        method="Measure eight-minus-four TabICL log odds on identical 2,048-person supports in both raw-feature and learned regional partitions. Subtract the matching ordinary-support eight-minus-four change in each case. Keep the signed minimum absolute regional change when both geometries agree, else zero. Transfer one quarter of this replicated term. Comparator arms transfer either individual regional change or their unconditional average at the same coefficient.",
        gate="Export only when the replicated transfer improves five-fold and preserves late accuracy, does at least as well as the unconditional average and both single geometries, and improves at least two folds.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        tag = "full" if k == "full" else f"fold{k}"
        q, common, (a, b) = contrast(tag, ids, y, groups)
        neutral = np.full(len(q), 0.5)

        def transfer(delta):
            return replay(best[q], neutral, expit(delta), 0.25, 1e-7)

        res = transfer(common)
        if k == "full":
            np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            report["changed_test"] = int(((res >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                neutral,
                expit(common),
                res,
                report,
                version="rank_first_replicated_view_change",
                weight=0.25,
            )
            return
        oof[:, q] = [res, transfer((a + b) / 2), transfer(a), transfer(b)]
        report["folds"][k] = comparison(y[q], best[q], res)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            report["comparators"] = {
                name: comparison(y[known], alt[known], oof[0, known])
                for name, alt in zip(("average", "raw", "learned"), oof[1:])
            }
            ok = (
                report["all"]["net"] > 0
                and report["later"]["net"] >= 0
                and min(f["net"] for f in report["comparators"].values()) >= 0
                and sum(f["net"] > 0 for f in report["folds"].values()) >= 2
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], report["all"]["net"], [v["net"] for v in report["comparators"].values()])
            if not ok:
                return


if __name__ == "__main__":
    main()
