"""Integrate selected anchor labels into relative and absolute three-passenger predictions."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.labeled_anchor_triples_d05.worker import STATES, OUT, REPORT
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

METHODS = ("shared", "relative", "absolute", "bank_a", "bank_b")


def decode(laws, labels):
    masks = STATES[None, None, :, 1:] == labels[:, :, None, :]
    forecasts = []
    for a in (masks[:, :, :, 0], masks[:, :, :, 1], masks.all(3)):
        selected = laws * a
        p = selected[:, :, :, :, STATES[:, 0]].sum(-1) / selected.sum(-1)
        forecasts.append(odds(p).mean(-1))
    baseline = (forecasts[0] + forecasts[1]) / 2
    return baseline, forecasts[2]


def read(tag, ids, y, t, q):
    source = OUT / f"{tag}.npz"
    before = []
    after = []
    with np.load(source) as z:
        for key, v in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], v)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        laws = z["laws"]
        np.testing.assert_allclose(laws.sum(-1), 1, atol=1e-8)
        b = [z["train0"], z["train1"]]
        groups = ids.astype("U4")
        assert not np.intersect1d(groups[b[0]], groups[b[1]]).size
        np.testing.assert_array_equal(np.sort(np.r_[*b]), t)
        for i, training in enumerate(b):
            m = z[f"triples{i}"]
            donors = m[:, :, 1:]
            labs = z[f"anchor_labels{i}"]
            np.testing.assert_array_equal(m[:, :, 0], np.broadcast_to(q[:, None], m.shape[:2]))
            np.testing.assert_array_equal(labs, y[donors])
            assert np.isin(donors, b[1 - i]).all() and not np.isin(donors, training).any()
            ordered = np.sort(groups[donors].reshape(len(q), -1), axis=1)
            assert (ordered[:, 1:] != ordered[:, :-1]).all()
            np.testing.assert_allclose(laws[i, :, 0], laws[i, :, 0, :, :, ::-1], atol=1e-12)
            lo, hi = decode(laws[i], labs)
            before.append(lo)
            after.append(hi)
    before, after = np.stack(before), np.stack(after)
    diff = after - before
    relative, absolute = shared_delta(*diff).swapaxes(0, 1)
    banks = shared_delta(diff[:, :, 0], diff[:, :, 1])
    moves = np.stack([shared_delta(relative, absolute), relative, absolute, *banks])
    prior = before.mean((0, 2))
    return expit(prior), expit(prior + moves), (expit(before), expit(after))


def main():
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full((2, len(y)), np.nan)
    held, native = (np.full((len(METHODS), 2, len(y)), np.nan) for _ in range(2))
    disagree = np.zeros(len(y), bool)
    all_patterns = True
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        tag = f"fold{k}"
        a, b, _ = read(tag, ids, y, t, q)
        base[:, q] = a
        native[:, :, q] = b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        path = ART / "view_disagreement_codes_d05" / f"{tag}_teachers.npz"
        if path.exists():
            with np.load(path) as z:
                np.testing.assert_array_equal(q, z["q"])
                v = z["prob"][:, len(t) :] >= 0.5
                disagree[q] = (v != v[:1]).any(0)
        else:
            all_patterns = False
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    strata = {"overall": known, "later": late}
    if all_patterns:
        strata.update(agreement=known & ~disagree, disagreement=known & disagree)
    for label, m in strata.items():
        report[label] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], base[j, m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(METHODS)
        }
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    quality = report["overall"]["shared"]["real"]["native"]
    report["full_fit"] = bool(
        a > max(0, b)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        old, new, _ = read("full", ids, y, np.arange(len(y)), q)
        out = replay(parent[q], old[0], new[0, 0], 0.25, 1e-7)
        report["changed"] = int(((out >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            old[0],
            new[0, 0],
            out,
            report,
            version="rank_first_labeled_reference_triples",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(a, b, report["later"]["shared"]["real"]["transfer"]["net"], quality["net"], report["full_fit"])


if __name__ == "__main__":
    main()
