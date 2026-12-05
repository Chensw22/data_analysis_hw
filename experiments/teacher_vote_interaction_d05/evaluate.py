"""Remove the three-way interaction while preserving every lower-order margin."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.teacher_vote_interaction_d05.worker import OUT, REPORT, BITS, SIGNS, VOTES
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def project(values):
    ordered = np.sort(values, axis=-1)[..., ::-1]
    thresholds = (np.cumsum(ordered, axis=-1) - 1) / np.arange(1, 9)
    idx = (ordered > thresholds).sum(-1) - 1
    return np.maximum(values - np.take_along_axis(thresholds, idx[..., None], axis=-1), 0.0)


def maxent(p):
    sign = SIGNS[:, 7]
    pos = sign > 0
    neg = ~pos
    low = -p[..., pos].min(-1)
    hi = p[..., neg].min(-1)
    for _ in range(48):
        t = (low + hi) / 2
        contrast = np.log(p + t[..., None] * sign) @ sign
        low = np.where(contrast < 0, t, low)
        hi = np.where(contrast < 0, hi, t)
    law = p + ((low + hi) / 2)[..., None] * sign
    np.testing.assert_allclose(law @ SIGNS[:, :7], p @ SIGNS[:, :7], atol=1e-11)
    np.testing.assert_allclose(np.log(law) @ sign, 0.0, atol=2e-7)
    return law


def check():
    np.testing.assert_array_equal(SIGNS @ SIGNS.T, 8 * np.eye(8))
    rng = np.random.default_rng(236)
    samples = rng.dirichlet(np.ones(8), size=100)
    np.testing.assert_allclose((samples @ SIGNS) @ SIGNS.T / 8, samples, atol=1e-12)
    pair = maxent(samples)
    np.testing.assert_allclose(maxent(pair), pair, atol=1e-12)
    assert np.all((samples * np.log(samples)).sum(1) >= (pair * np.log(pair)).sum(1) - 1e-12)
    # Exponential tilts with one- and two-bit statistics are fixed points.
    z = rng.normal(size=(50, 7)) @ SIGNS[:, :7].T
    p = np.exp(z - z.max(1, keepdims=True))
    p /= p.sum(1, keepdims=True)
    np.testing.assert_allclose(maxent(p), p, atol=1e-12)


def read(tag, ids, y, t, q):
    src = VOTES / f"{tag}_teachers.npz"
    with np.load(OUT / f"{tag}.npz") as z, np.load(src) as tc:
        for k, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[k], val)
        v = tc["prob"][1:].T >= 0.5
        np.testing.assert_array_equal(v[: len(t)], z["training_votes"][0])
        np.testing.assert_array_equal(v[len(t) :], z["query_votes"])
        for c in (0, 1):
            hist = [np.bincount(a[y[t] == c] @ np.array([1, 2]), minlength=4) for a in z["training_votes"]]
            np.testing.assert_array_equal(*hist)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json") and z["source"].item() == sha256(src)
        direct = z["direct"]
        raw = z["moments"] @ SIGNS.T / 8
        law = project(raw)
    p = np.stack([direct, law])
    p = (len(t) * p + 1 / 8) / (len(t) + 1)
    pair = maxent(p)
    bits = v[len(t) :].astype(int) @ BITS[1:]

    def condition(arr):
        idx = np.broadcast_to(bits, arr.shape[:-1])
        a = np.take_along_axis(arr, idx[..., None], axis=-1)[..., 0]
        b = np.take_along_axis(arr, (idx + 1)[..., None], axis=-1)[..., 0]
        return b / (a + b)

    base, full = condition(pair), condition(p)
    diff = odds(full) - odds(base)
    prior = odds(base).mean(0)
    heads = expit(prior + np.concatenate([shared_delta(*diff)[None], diff]))
    scores = np.zeros((2, 2, len(q)))
    if tag != "full":
        index = bits + y[q].astype(int)
        for i, pr in enumerate((pair, p)):
            scores[i] = np.log(pr[:, :, np.arange(len(q)), index]).mean(0)
    return expit(prior), heads, scores, bits, (base, full, raw.min(-1) < 0)


def main():
    check()
    ids, y, parent, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((2, len(y)), np.nan)
    mass = np.full((2, 2, len(y)), np.nan)
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    disagree = np.zeros(len(y), bool)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, infeasible={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, l, bits, e = read(f"fold{k}", ids, y, t, q)
        old[:, q] = a
        native[:, :, q] = b
        mass[:, :, q] = l
        disagree[q] = np.isin(bits, [2, 4])
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
        report["infeasible"][str(k)] = e[2].sum(1).tolist()
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for name, m in (
        ("overall", known),
        ("later", later),
        ("disagreement", known & disagree),
        ("agreement", known & ~disagree),
    ):
        report[name] = {
            meth: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], old[j, m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, meth in enumerate(("shared", "direct", "moments"))
        }
    loss = -mass[:, :, known].mean(2)
    report["held_joint_log_loss"] = dict(pairwise=loss[0].tolist(), three_way=loss[1].tolist())
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    report["full_fit"] = bool(
        a > max(0, b)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and loss[1, 0] < loss[0, 0]
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, *_ = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a[0], b[0, 0], 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[0, 0],
            pred,
            report,
            version="rank_first_teacher_vote_interaction",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["overall"]["shared"]["real"]["transfer"]["net"],
        report["overall"]["shared"]["shuffled"]["transfer"]["net"],
        loss,
        report["full_fit"],
    )


if __name__ == "__main__":
    main()
