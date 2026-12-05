"""Check new service, denoising and score-dependence votes against the prior held-booking panel."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.conditional_score_copula_d05.run import forecast as copula
from experiments.discrete_receipt_diffusion_d05.evaluate import forecast as discrete
from experiments.receipt_composition_density_d05.coverage import remaining as prior
from experiments.receipt_diffusion_d05.evaluate import forecast as amounts
from experiments.receipt_heterogeneity_d05.evaluate import forecast as patterns
from experiments.tabicl_receipt_auth_d05.evaluate import forecast as tabicl
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/discrete_receipt_diffusion_d05"


def remaining():
    previous, held, vote, eligible = prior()
    ids, y, _, known, _ = load_booking_conformity()
    truth = y[known]
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    bank = {}
    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        pos = np.searchsorted(np.flatnonzero(known), q)

        def add(key, v):
            arr = bank.setdefault(key, np.full(len(held), np.nan))
            assert np.isnan(arr[pos]).all() and np.isfinite(v).all()
            arr[pos] = v

        for label, read in (
            ("tabicl", tabicl),
            ("heterogeneity", patterns),
            ("amount_diffusion", amounts),
            ("discrete_diffusion", discrete),
        ):
            a, b = read(tag, ids, y, t, q)
            add(label + "_baseline", a)
            for mode, matrix in zip(("direct", "shared"), b):
                for arm, v in zip(("true", "placebo"), matrix):
                    add(label + "_" + mode + "_" + arm, v)
        for mode in ("first", "second", "pooled"):
            _, pred = copula(tag, ids, y, q, mode)
            for arm, v in zip(("true", "shuffled_correlation", "shuffled_encoding"), pred):
                add("copula_" + mode + "_" + arm, v)
        with np.load(ART / "tabicl_receipt_auth_d05" / f"{tag}.npz") as z:
            raw = z["prob"].reshape(2, len(q), 2, 2)
            for arm, p in zip(("true", "placebo"), raw):
                add("tabicl_marginal_" + arm, p[:, 1].sum(1))
                add("tabicl_genuine_" + arm, p[:, 1, 1] / p[:, :, 1].sum(1))
    matrix = np.stack(list(bank.values()))
    assert np.isfinite(matrix).all() and ((matrix >= 0) & (matrix <= 1)).all()
    dissent = {k: (p >= 0.5) != vote for k, p in bank.items()}
    primary = (
        "tabicl_shared_true",
        "heterogeneity_shared_true",
        "copula_pooled_true",
        "amount_diffusion_direct_true",
        "discrete_diffusion_direct_true",
    )
    wrong = truth != vote

    def count(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    union = np.logical_or.reduce(list(dissent.values()))
    report = dict(
        prior_errors=previous["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        any_native=count(union),
        primary=count(np.logical_or.reduce([dissent[k] for k in primary])),
        primary_heads=primary,
        remaining=int((eligible & wrong & ~union).sum()),
        heads={name: count(m) for name, m in dissent.items()},
    )
    assert report["remaining"] + report["any_native"]["fixed"] == report["prior_errors"]
    return report, held, vote, eligible & ~union


if __name__ == "__main__":
    report, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["any_native"], report["remaining"], flush=True)
