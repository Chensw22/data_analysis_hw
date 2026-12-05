"""Extend the exact held-vote audit with a new pairing and compositional interactions."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.receipt_composition_density_d05.evaluate import OUT, REPORT, forecast, totals
from experiments.receipt_pair_density_d05.coverage import remaining as prior
from experiments.receipt_pair_density_d05.evaluate import read
from experiments.receipt_pair_density_d05.interaction import forecast as broad
from experiments.receipt_pair_density_d05.replicate import shared
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prev, held, vote, eligible = prior()
    ids, y, _, known, _ = load_booking_conformity()
    truth = y[known]
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    total = totals(ids)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    bank = {}
    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        pos = np.searchsorted(np.flatnonzero(known), q)

        def add(name, idx, probs):
            vector = bank.setdefault(name, np.full(len(held), np.nan))
            assert np.isnan(vector[idx]).all() and np.isfinite(probs).all()
            vector[idx] = probs

        new_marg, new_obs = read(tag, ids, y, t, q, True)
        _, _, reconstructed, *_ = broad(tag, ids, y, t, q, True)
        _, repeat, _ = shared(tag, ids, y, t, q)
        active, a, b, d, j, _ = forecast(tag, ids, y, t, q, total)
        with np.load(OUT / f"{tag}.npz") as z:
            raw = z["prob"].reshape(2, active.sum(), 2, 2)
        add("composition_independent", pos[active], a)
        add("composition_joint", pos[active], j)
        for i, arm in enumerate(("true", "permuted")):
            for label, values in (
                ("replica_marginal", new_marg),
                ("replica_observed", new_obs),
                ("replica_inferred", reconstructed),
                ("replica_consensus", repeat[1]),
                ("replicated_consensus", repeat[2]),
            ):
                add(label + "_" + arm, pos, values[i])
            for label, probs in (
                ("composition_marginal", raw[i, :, 1, :].sum(1)),
                ("composition_observed", raw[i, :, 1, 1] / raw[i, :, :, 1].sum(1)),
                ("composition_consensus", b[i]),
                ("composition_inferred", d[i]),
            ):
                add(label + "_" + arm, pos[active], probs)
    wrong = truth != vote

    def counts(mask):
        return dict(fixed=int((eligible & wrong & mask).sum()), harmed=int((eligible & ~wrong & mask).sum()))

    dissent = {k: np.isfinite(p) & ((p >= 0.5) != vote) for k, p in bank.items()}
    union = np.logical_or.reduce(list(dissent.values()))
    primary = dissent["replicated_consensus_true"] | dissent["composition_consensus_true"]
    report = dict(
        prior_errors=prev["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        primary=counts(primary),
        any_native=counts(union),
        remaining=int((eligible & wrong & ~union).sum()),
        heads={k: dict(evaluated=int(np.isfinite(p).sum()), **counts(dissent[k])) for k, p in bank.items()},
    )
    assert report["prior_errors"] == report["remaining"] + report["any_native"]["fixed"]
    return report, held, vote, eligible & ~union


if __name__ == "__main__":
    report, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["any_native"], report["remaining"], flush=True)
