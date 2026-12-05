"""Bound the decisions attainable by any teacher-conditioned decoder of the fitted joint forecasts."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.booking_chain_d05.coverage import remaining
from experiments.hypothetical_difficulty_d05.run import OUT, REPORT, codes, average, replay
from scored_context_incumbent import ART, load_booking_conformity


def conditional(joint, pair):
    rows = np.arange(len(joint))
    no = joint[rows, 0, pair[:, 0]]
    yes = joint[rows, 1, pair[:, 1]]
    return yes / (yes + no)


def bounds(joint, cut, teachers, parent):
    n = len(joint)
    # Codes are constant between -cut[0] and cut[1]. Including both breakpoints also handles equal cuts.
    a, b = sorted([-cut[0], cut[1]])
    samples = np.array([a - 1, a, (a + b) / 2, b, b + 1])
    possible = np.unique(codes(samples, cut), axis=0)
    candidates = np.stack([conditional(joint, np.broadcast_to(pair, (n, 2))) for pair in possible])
    observed = np.stack([conditional(joint, codes(logit(p.clip(1e-7, 1 - 1e-7)), cut)) for p in teachers])
    limits = np.stack([candidates.min(0), candidates.max(0)])
    measured = np.stack([observed.min(0), observed.max(0)])
    assert (measured[0] >= limits[0] - 1e-10).all() and (measured[1] <= limits[1] + 1e-10).all()
    # Ratios from mixtures of feasible joint masses lie between their component ratios.
    marginal = joint[:, 1].sum(1)

    def transfer(native):
        return replay(parent, marginal, average(marginal, native), 0.5, 1e-7)

    return limits, measured, transfer(limits), transfer(measured)


def main():
    ids, y, best, known, _ = load_booking_conformity()
    _, held, vote, elig = remaining()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f = z["folds"][0, : len(y)]
    panels = {}
    for scope in ("ordinary", "regional"):
        limits = np.full((4, 2, len(y)), np.nan)
        for k in range(5):
            tag = f"fold{k}"
            q = np.flatnonzero(known & (f == k))
            with np.load(OUT / f"{tag}_teachers.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                p = z["p"]
            files = [(np.ones(len(q), bool), ART / "risk_subclasses_d05" / f"{tag}_balanced.npz")]
            if scope == "regional":
                with np.load(ART / "tabicl_label_sensitive_distance_d04" / f"{tag}_geometry.npz") as z:
                    route = z["assignments"][0]
                files = [
                    (route == c, ART / "regional_difficulty_d05" / f"{tag}_region{c}.npz") for c in range(6)
                ]
            for mask, path in files:
                ix = q[mask]
                with np.load(path) as z:
                    np.testing.assert_array_equal(z["q"], ix)
                    joint = z["joint"][0].reshape(-1, 2, 2)
                    cuts = z["thresholds"]
                limits[:, :, ix] = bounds(joint, cuts, p[:, mask], best[ix])
        np.testing.assert_array_equal(np.isfinite(limits), np.tile(known, (4, 2, 1)))
        results = {}
        for (lo, hi), name in zip(
            limits,
            (
                "native_any_teacher",
                "native_observed_teachers",
                "transfer_any_teacher",
                "transfer_observed_teachers",
            ),
        ):
            l, h = lo[known] >= 0.5, hi[known] >= 0.5
            assert (l <= h).all()

            def audit(ref, mask):
                wrong = ref != y[known]
                can_oppose = np.where(ref, ~l, h)
                return dict(
                    rows=int(mask.sum()),
                    original_errors=int((mask & wrong).sum()),
                    potentially_repairable=int((mask & wrong & can_oppose).sum()),
                    potentially_harmed=int((mask & ~wrong & can_oppose).sum()),
                    forced_change=int((mask & (l == h) & (l != ref)).sum()),
                )

            results[name] = dict(
                all=audit(best[: len(y)][known] >= 0.5, np.ones(len(held), bool)), unanimous=audit(vote, elig)
            )
        panels[scope] = results
    report = dict(
        reference=59376537,
        scope="Training-only limits from a single scalar teacher shared by both hypothetical outcomes. Per-passenger choices can depend on the outcome for calculating this upper bound; these are not deployable predictions. Observed bounds restrict the decoder to mixtures of the three actual teachers. Transfers use the preregistered marginal blend and incumbent weight.",
        results=panels,
    )
    (REPORT / "decoder_limits.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        {
            s: {k: v["unanimous"]["potentially_repairable"] for k, v in stats.items()}
            for s, stats in panels.items()
        }
    )


if __name__ == "__main__":
    main()
