"""Integrate all unknown transported counts and verify the booking marginals."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import logsumexp, softmax
from experiments.booking_subset_energy_d05.design import by_size, OUT, REPORT
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

METHODS = ("shared", "ridge", "trees")


def integrate(tag, ids, y, t, q, prior, strength):
    expect = by_size(ids, q)
    result = np.broadcast_to(prior, (3, 2, len(q))).copy()
    active = np.zeros(len(q), bool)
    logs = []
    source = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    with np.load(OUT / f"{tag}.npz") as z:
        for key, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json") and z["source"].item() == sha256(
            source
        )
        for n, rows in expect.items():
            np.testing.assert_array_equal(rows, z[f"rows{n}"])
            ix = np.searchsorted(q, rows)
            np.testing.assert_array_equal(q[ix], rows)
            p = prior[ix].clip(1e-10, 1 - 1e-10)
            active[ix] = True
            all_positive = p.prod(axis=1)
            marg = np.broadcast_to(all_positive[None, None, :, None], (3, 2, *p.shape)).copy()
            reconstructed = np.broadcast_to(all_positive[:, None], p.shape).copy()
            pmf = (1 - p).prod(axis=1) + all_positive
            for k in range(1, n):
                s = z[f"states{n}_{k}"]
                assert (s.sum(1) == k).all() and len(np.unique(s, axis=0)) == len(s)
                log_prob = np.log1p(-p).sum(1)[:, None] + odds(p) @ s.T
                lmass = logsumexp(log_prob, axis=1)
                mass = np.exp(lmass)
                pmf += mass
                base = log_prob - lmass[:, None]
                reconstructed += mass[:, None] * (np.exp(base) @ s)
                pred = z[f"pred{n}_{k}"]
                np.testing.assert_allclose(pred.mean(-1), 0.0, atol=1e-12)
                delta = (pred[1:] - pred[:1]).swapaxes(0, 1)
                move = np.concatenate([shared_delta(*delta)[None], delta])
                score = base + strength * move
                cond = softmax(score, axis=-1)
                marg += mass[:, None] * (cond @ s)
                if tag != "full":
                    goal = (y[rows][:, None, :] == s[None]).all(-1)
                    sel = goal.any(1)
                    assert (goal.sum(1) <= 1).all()
                    actual = np.argmax(goal[sel], axis=1)
                    pos = np.arange(sel.sum())
                    ll = (score - logsumexp(score, axis=-1, keepdims=True))[:, :, sel]
                    ll = ll[:, :, pos, actual]
                    baseline = base[sel][pos, actual]
                    logs.extend(zip(baseline, ll.transpose(2, 0, 1), strict=True))
            np.testing.assert_allclose(pmf, 1.0, atol=1e-11)
            np.testing.assert_allclose(reconstructed, p, atol=1e-10)
            np.testing.assert_allclose(marg.sum(-1), np.broadcast_to(p.sum(-1), marg.shape[:-1]), atol=1e-10)
            result[:, :, ix] = marg
    assert np.isfinite(result).all() and ((result >= 0) & (result <= 1)).all()
    return result, active, logs


def read(tag, ids, y, parent, t, q):
    with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as z:
        np.testing.assert_array_equal(q, z["query"])
        native = z["p"]
    moved, valid, logs = integrate(tag, ids, y, t, q, parent[q], 0.25)
    preds, check, _ = integrate(tag, ids, y, t, q, native, 1.0)
    np.testing.assert_array_equal(check, valid)
    return moved, native, preds, valid, logs


def main():
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        fold, reserved = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    moved, native = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    base = np.full(len(y), np.nan)
    valid = np.zeros(len(y), bool)
    logs = []
    report = dict(protocol=sha256(REPORT / "protocol.json"), reference=59376537, folds={})
    for k in range(5):
        t, q = np.flatnonzero(~reserved & (fold != k)), np.flatnonzero(known & (fold == k))
        preds, b, n, ok, ll = read(f"fold{k}", ids, y, parent, t, q)
        moved[:, :, q], base[q], native[:, :, q], valid[q] = preds, b, n, ok
        logs.extend(ll)
        report["folds"][str(k)] = comparison(y[q], parent[q], preds[0, 0])
    np.testing.assert_array_equal(np.isfinite(moved), np.broadcast_to(known, moved.shape))
    before, after = zip(*logs, strict=True)
    loss = float(-np.mean(before))
    new = -np.stack(after).mean(0)
    report["mixed_bookings"] = len(logs)
    report["subset_log_loss"] = dict(
        prior=loss, models={method: new[i].tolist() for i, method in enumerate(METHODS)}
    )
    for name, mask in (("overall", known), ("later", late), ("eligible", valid)):
        report[name] = {
            m: {
                a: dict(
                    transfer=comparison(y[mask], parent[: len(y)][mask], moved[i, j, mask]),
                    native=comparison(y[mask], base[mask], native[i, j, mask]),
                )
                for j, a in enumerate(("real", "shuffled"))
            }
            for i, m in enumerate(METHODS)
        }
    real, null = [r["transfer"]["net"] for r in report["overall"]["shared"].values()]
    report["full_fit"] = bool(
        real > max(0, null) and report["later"]["shared"]["real"]["transfer"]["net"] >= 0 and new[0, 0] < loss
    )
    if report["full_fit"] and (OUT / "full.npz").is_file():
        q = np.arange(len(y), len(ids))
        t = np.arange(len(y))
        updated, *_ = read("full", ids, y, parent, t, q)
        p = parent[q]
        b = updated[0, 0]
        final = replay(p, p, b, 1.0, 1e-7)
        assert len(q) == 4277
        np.testing.assert_allclose(final, b, atol=1e-10)
        report.update(changed=int(((final >= 0.5) != (p >= 0.5)).sum()))
        freeze(ids[q], p, p, b, final, report, version="rank_first_booking_subset_energy", weight=1.0)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        real,
        null,
        report["later"]["shared"]["real"]["transfer"]["net"],
        len(logs),
        loss,
        new[0],
        report["full_fit"],
    )


if __name__ == "__main__":
    main()
