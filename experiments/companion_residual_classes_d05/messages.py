"""Send a probabilistic message about other members' residual count without observing their outcomes."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.companion_residual_classes_d05.evaluate import OUT, REPORT, read
from experiments.lookahead_boost_d05.residual import teacher_offset
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def group_message(base, expected, conditional, prior):
    n = len(base)
    z = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    weights = np.prod(np.where(z, base, 1 - base), axis=1)
    event = z.sum(1)[:, None] - z > expected.sum() - expected
    total = weights @ event
    assert ((total > 0) & (total < 1)).all()
    one = (z.T @ (weights[:, None] * event)) / total
    zero = (z.T @ (weights[:, None] * ~event)) / (1 - total)
    np.testing.assert_allclose(
        one * total + zero * (1 - total), np.broadcast_to(base[:, None], one.shape), atol=1e-9
    )
    revised = expit(odds(total)[None, :, None] + odds(conditional) - odds(prior))
    predictions = (1 - base) * revised[:, :, 0] + base * revised[:, :, 1]
    sent = zero + predictions[:, None, :] * (one - zero)
    mask = ~np.eye(n, dtype=bool)
    return (sent * mask).sum(2) / (n - 1)


def forecast(tag, ids, y, t, q, parent):
    a, _, _ = read(tag, ids, y, t, q)
    teacher = expit(teacher_offset(tag, t, q, ids)[len(t) :])
    with np.load(OUT / f"{tag}.npz") as z:
        size, labels, s = z["size"], z["classes"], z["s"]
        joint = z["joint"].reshape(2, len(q), 2, 3)
    raw = joint[:, :, :, 2] / joint[:, :, :, 1:].sum(3)
    g = ids.astype("U4")
    _, inv, count = np.unique(g, return_inverse=True, return_counts=True)
    support_size = count[inv[s]]
    priors = {}
    for tier in (2, 3, 4):
        rates = []
        for c in (0, 1):
            rows = (np.minimum(support_size, 4) == tier) & (y[s] == c)
            rates.append(((labels[:, rows] % 3 == 2).sum(1) + 0.5) / (rows.sum() + 1))
        priors[tier] = np.stack(rates, axis=1)[:, None, :]
    bases = np.stack([parent[q], a[0]])
    heads = np.broadcast_to(bases[:, None, :], (2, 2, len(q))).copy()
    active = np.zeros(len(q), bool)
    ordered = np.argsort(inv[q], kind="stable")
    splits = np.flatnonzero(np.diff(inv[q][ordered])) + 1
    for members in np.split(ordered, splits):
        n = len(members)
        if n < 2 or n != size[members[0]]:
            continue
        active[members] = True
        for i, base in enumerate(bases):
            heads[i][:, members] = group_message(
                base[members], teacher[members], raw[:, members], priors[min(n, 4)]
            )
    return bases, heads, active


def main():
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((2, len(y)), np.nan)
    heads, scores = (np.full((2, 2, len(y)), np.nan) for _ in range(2))
    active = np.zeros(len(y), bool)
    report = dict(reference=59376537, protocol=sha256(REPORT / "messages_protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, valid = forecast(f"fold{k}", ids, y, t, q, parent)
        old[:, q], heads[:, :, q], active[q] = a, b, valid
        scores[:, :, q] = replay(parent[q], a[:, None, :], b, 0.5, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], scores[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    for phase, m in (("overall", known), ("later", late), ("complete_group", active)):
        report[phase] = {
            method: {
                arm: dict(
                    native=comparison(y[m], old[i, m], heads[i, j, m]),
                    transfer=comparison(y[m], parent[: len(y)][m], scores[i, j, m]),
                )
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, method in enumerate(("incumbent", "native4"))
        }
    real, null = [v["transfer"] for v in report["overall"]["incumbent"].values()]
    report["full_fit"] = (
        real["net"] > max(0, null["net"])
        and report["later"]["incumbent"]["real"]["transfer"]["net"] >= 0
        and real["after_log_loss"] <= real["before_log_loss"]
    )
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, active = forecast("full", ids, y, np.arange(len(y)), q, parent)
        pred = replay(parent[q], a[0], b[0, 0], 0.5, 1e-7)
        report.update(
            eligible_test=int(active.sum()), test_changes=int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        )
        freeze(
            ids[q],
            parent[q],
            a[0],
            b[0, 0],
            pred,
            report,
            version="rank_first_companion_residual_messages",
            weight=0.5,
        )
    (REPORT / "messages.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real["net"], null["net"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
