"""Integrate teacher uncertainty about the two outcome-specific feasible subclasses."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.hypothetical_difficulty_d05.run import OUT, REPORT, average, comparison, freeze, replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def permute_spread(teachers):
    m = teachers.mean(0)
    eta = logit(teachers.clip(1e-8, 1 - 1e-8))
    delta = eta - eta.mean(0)
    order = np.arange(len(m))
    rng = np.random.default_rng(441)
    for ix in np.array_split(np.argsort(m, kind="stable"), 10):
        order[ix] = rng.permutation(ix)
    delta = delta[:, order]
    lo = np.full(len(m), -40.0)
    hi = -lo
    for _ in range(46):
        mid = (lo + hi) / 2
        too_small = expit(delta + mid).mean(0) < m
        lo = np.where(too_small, mid, lo)
        hi = np.where(too_small, hi, mid)
    result = expit(delta + (hi + lo) / 2)
    np.testing.assert_allclose(result.mean(0), m, rtol=0, atol=1e-11)
    return result


def mixtures(joint, teacher, cut):
    signs = np.array([-1.0, 1.0])
    votes = (logit(teacher.clip(1e-7, 1 - 1e-7))[:, :, None] * signs < cut).mean(0)
    mass = (1 - votes) * joint[:, :, :, 0] + votes * joint[:, :, :, 1]
    pred = mass[:, :, 1] / mass.sum(2)
    assert np.isfinite(pred).all()
    return pred, ((votes > 0) & (votes < 1)).any(1)


def forecast(tag, ids, y, q):
    with np.load(OUT / f"{tag}_teachers.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        p = z["p"]
    with np.load(ART / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz") as z:
        np.testing.assert_array_equal(z["q"], q)
        supports, route = z["supports"][0], z["assignments"][0]
    shuffled = permute_spread(p)
    old = np.full((4, len(q)), np.nan)
    heads = old.copy()
    ambiguous = np.zeros(len(q), bool)
    for c, s in enumerate(supports):
        mask = route == c
        with np.load(ART / "regional_difficulty_d05" / f"{tag}_region{c}.npz") as z:
            np.testing.assert_array_equal(z["s"], s)
            np.testing.assert_array_equal(z["ids"], ids[q[mask]])
            np.testing.assert_array_equal(z["labels"] // 2, np.tile(y[s], (2, 1)))
            joint = z["joint"].reshape(2, mask.sum(), 2, 2)
            cut = z["thresholds"]
        marginal = joint[:, :, 1, :].sum(2)
        mix, ambiguous[mask] = mixtures(joint, p[:, mask], cut)
        fake_spread, _ = mixtures(joint, shuffled[:, mask], cut)
        plug, _ = mixtures(joint, p[:, mask].mean(0, keepdims=True), cut)
        for i, (arm, val) in enumerate(((0, mix[0]), (1, mix[1]), (0, fake_spread[0]), (0, plug[0]))):
            old[i, mask] = marginal[arm]
            heads[i, mask] = average(marginal[arm], val)
    np.testing.assert_allclose(heads[0, ~ambiguous], heads[3, ~ambiguous], atol=1e-12)
    if tag != "full":
        with np.load(OUT / f"{tag}.npz") as z:
            np.testing.assert_allclose(z["new"][2, 0], heads[3], atol=1e-12)
    np.savez_compressed(OUT / f"{tag}_mixture.npz", q=q, ids=ids[q], old=old, new=heads, ambiguous=ambiguous)
    return old, heads, ambiguous


def main():
    ids, y, best, known, later = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    scores = np.full((4, len(y)), np.nan)
    active = np.zeros(len(y), bool)
    report = dict(reference=59376537, protocol=sha256(REPORT / "teacher_spread_protocol.json"), folds={})
    for k in (4, 0, 1, 2, 3):
        q = np.flatnonzero(known & (f == k))
        a, b, active[q] = forecast(f"fold{k}", ids, y, q)
        scores[:, q] = replay(best[q], a, b, 0.5, 1e-7)
        report["folds"][str(k)] = comparison(y[q], best[q], scores[0, q])
    np.testing.assert_array_equal(np.isfinite(scores), np.tile(known, (4, 1)))

    def stats(mask):
        return [comparison(y[mask], best[: len(y)][mask], p[mask]) for p in scores]

    report.update(
        all=stats(known),
        later=stats(later),
        uncertain_rows=int(active.sum()),
        versus_plugin=comparison(y[known], scores[3, known], scores[0, known]),
    )
    n0, n1, *_ = [s["net"] for s in report["all"]]
    report["full_fit"] = n0 > 0 and n0 > n1 and report["later"][0]["net"] >= -2
    if report["full_fit"] and (ART / "regional_difficulty_d05/full_region5.npz").is_file():
        q = np.arange(len(y), len(ids))
        a, b, amb = forecast("full", ids, y, q)
        final = replay(best[q], a[0], b[0], 0.5, 1e-7)
        report.update(
            test_uncertain=int(amb.sum()), test_changes=int(((final >= 0.5) != (best[q] >= 0.5)).sum())
        )
        freeze(
            ids[q], best[q], a[0], b[0], final, report, version="rank_first_mixture_difficulty", weight=0.5
        )
    (REPORT / "teacher_spread.json").write_text(json.dumps(report, indent=2) + "\n")
    print([s["net"] for s in report["all"]], report["full_fit"], report.get("test_changes"), flush=True)


if __name__ == "__main__":
    main()
