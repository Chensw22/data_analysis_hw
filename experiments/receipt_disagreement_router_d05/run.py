"""Learn to accept or reject a joint generative model's dissent on separate held bookings."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.model_selection import GroupKFold
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.discrete_receipt_diffusion_d05.evaluate import forecast as discrete
from experiments.joint_receipt_diffusion_d05.evaluate import forecast as joint
from experiments.receipt_heterogeneity_d05.evaluate import odds, groups_for_report
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/receipt_disagreement_router_d05"
OUT = ART / REPORT.name


def features(tag, ids, y, t, q, p, groups):
    base, claims = joint(tag, ids, y, t, q)
    challenger = claims[0, 0]
    sign = np.where(challenger >= 0.5, 1, -1)
    active = (challenger >= 0.5) != (p >= 0.5)
    a, b = discrete(tag, ids, y, t, q)
    with np.load(ART / "joint_receipt_diffusion_d05" / f"{tag}.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        amount = z["density"][0, 1] - z["density"][0, 0]
    with np.load(ART / "tabicl_receipt_auth_d05" / f"{tag}.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        mass = z["prob"][0].reshape(-1, 2, 2)
        authentic = mass[:, 1, 1] / mass[:, :, 1].sum(1)
    cols = np.column_stack(
        [
            sign * odds(challenger),
            sign * (odds(challenger) - odds(base)),
            sign * odds(authentic),
            sign * (odds(b[0, 0]) - odds(a)),
            sign * np.clip(amount, -3, 3),
            groups["any_positive"][q],
            groups["partial_without_positive"][q],
        ]
    )
    return active, sign, cols


def learn(base, xx, truth, bp, xt):
    offset = -abs(odds(base))
    query = -abs(odds(bp))
    scale = max(0.02, offset.std())
    x = np.c_[np.ones(len(base)), (offset - offset.mean()) / scale]
    q = np.c_[np.ones(len(bp)), (query - offset.mean()) / scale]
    m = xx.mean(0)
    sd = xx.std(0).clip(0.02)
    xc = (xx - m) / sd
    xq = (xt - m) / sd
    bins = 4 * (base >= 0.5).astype(int) + np.digitize(-offset, [0.5, 1.2, 2.4])
    shuffle = np.arange(len(base))
    rng = np.random.default_rng(774)
    for b in np.unique(bins):
        select = np.flatnonzero(bins == b)
        shuffle[select] = rng.permutation(select)
    results = []
    for extra in (xc, xc[shuffle]):
        design = np.c_[x, extra]
        ridge = np.r_[1.0, np.full(design.shape[1] - 1, 16.0)]

        def objective(w):
            eta = offset + design @ w
            return (np.logaddexp(0, eta) - truth * eta).sum() + 0.5 * ridge @ w**2, design.T @ (
                expit(eta) - truth
            ) + ridge * w

        model = minimize(objective, np.zeros(design.shape[1]), jac=True, method="L-BFGS-B")
        assert model.success, model.message
        results.append(query + np.c_[q, xq] @ model.x)
    return np.stack(results)


def main():
    ids, y, parent, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    groups = groups_for_report(ids)
    bookings = ids.astype("U4")
    scores = np.full((2, len(y)), np.nan)
    eligibility = np.zeros(len(y), bool)
    banks = []
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        assert not np.intersect1d(bookings[t], bookings[q]).size
        active, sg, x = features(f"fold{k}", ids, y, t, q, parent[q], groups)
        scores[:, q] = parent[q]
        eligibility[q] = active
        q, sg, x = q[active], sg[active], x[active]
        success = (sg > 0) == y[q]
        for train, ask in GroupKFold(3, shuffle=True, random_state=774).split(q, groups=bookings[q]):
            assert not np.intersect1d(bookings[q[train]], bookings[q[ask]]).size
            out = learn(parent[q[train]], x[train], success[train], parent[q[ask]], x[ask])
            scores[:, q[ask]] = expit(sg[ask] * out)
        report["folds"][str(k)] = comparison(y[q], parent[q], scores[0, q])
        banks.append((q, x, success))
    assert np.array_equal(np.isfinite(scores), np.broadcast_to(known, scores.shape))
    scopes = dict(overall=known, later=later, disagreements=eligibility)
    scopes.update({name: known & m[: len(y)] for name, m in groups.items()})
    for phase, m in scopes.items():
        report[phase] = [comparison(y[m], parent[: len(y)][m], p[m]) for p in scores]
    real, ctrl = report["overall"]
    report["full_fit"] = real["net"] > max(0, ctrl["net"]) and report["later"][0]["net"] >= 0
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / "held.npz",
        q=np.flatnonzero(known),
        ids=ids[: len(y)][known],
        scores=scores[:, known],
        active=eligibility[known],
    )
    if report["full_fit"]:
        ask = np.arange(len(y), len(ids))
        active, sg, x = features("full", ids, y, np.arange(len(y)), ask, parent[ask], groups)
        logits = np.mean(
            [learn(parent[q], tx, succeed, parent[ask[active]], x[active])[0] for q, tx, succeed in banks],
            axis=0,
        )
        p = parent[ask].copy()
        p[active] = expit(sg[active] * logits)
        final = replay(parent[ask], parent[ask], p, 1.0, 1e-7)
        report.update(
            eligible_test=int(active.sum()), test_changes=int(((final >= 0.5) != (parent[ask] >= 0.5)).sum())
        )
        freeze(
            ids[ask],
            parent[ask],
            parent[ask],
            p,
            final,
            report,
            version="rank_first_receipt_disagreement_router",
            weight=1.0,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real["net"], ctrl["net"], report["disagreements"][0]["rows"], report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
