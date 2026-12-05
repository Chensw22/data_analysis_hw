"""Separate available dissenting votes from actual routed changes in previously unanimous cases."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.receipt_composition_density_d05.coverage import remaining as panel
from experiments.receipt_disagreement_router_d05.run import OUT, REPORT
from scored_context_incumbent import load_booking_conformity


def main():
    prior, held, vote, eligible = panel()
    ids, y, base, known, _ = load_booking_conformity()
    truth = y[known]
    initial = base[: len(y)][known] >= 0.5
    with np.load(OUT / "held.npz") as z:
        np.testing.assert_array_equal(z["ids"], held)
        np.testing.assert_array_equal(held, ids[: len(y)][known])
        active = z["active"]
        scores = z["scores"]

    def counts(changed):
        return dict(
            changed=int(changed.sum()),
            fixed=int((changed & (initial != truth)).sum()),
            harmed=int((changed & (initial == truth)).sum()),
        )

    report = dict(
        previously_unanimous_wrong=prior["remaining"],
        prior_vote_differs_from_reference=int((eligible & (initial != vote)).sum()),
        scopes={},
    )
    for phase, mask in (("all_held", np.ones(len(held), bool)), ("previously_unanimous", eligible)):
        report["scopes"][phase] = dict(
            offered=counts(mask & active),
            real_route=counts(mask & ((scores[0] >= 0.5) != initial)),
            permuted_route=counts(mask & ((scores[1] >= 0.5) != initial)),
        )
    (REPORT / "routing_audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["scopes"]["previously_unanimous"], flush=True)


if __name__ == "__main__":
    main()
