"""Audit actual native forecasts on previously unanimous errors for this research batch."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.booking_graph_variation_d05.coverage import remaining as previous
from experiments.independent_booking_partition_d05.coverage import Ballots
from experiments.new_foundation_models_d05 import run as single
from experiments.native_graph_context_d05 import run as graph
from experiments.orthogonal_donor_votes_d05 import run as orthogonal
from experiments.service_chain_likelihood_d05 import run as service
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.receipt_index_directions_d05.run import get_rows, roster, odds
from scored_context_incumbent import load_booking_conformity


def remaining():
    previous_report, held, vote, eligible = previous()
    ids, y, _, known, _ = load_booking_conformity()
    state = single.states(ids)
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held)
    current = Ballots(rows, vote)
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        for family in ("inpriora", "predictlm"):
            b, p = single.read(family, tag, ids, y, t, q, state)
            current.both(family, q, b, p[None])
        for name, mod in (
            ("native_graph", graph),
            ("orthogonal_votes", orthogonal),
            ("service_chains", service),
        ):
            base, p = mod.read(tag, ids, y, t, q)
            current.both(name, q, base, p)
            with np.load(mod.OUT / f"{tag}.npz") as z:
                current.save(name, "individual", q, z["p"])
        with np.load(service.OUT / f"{tag}.npz") as z:
            current.save("service_chains", "bayes", q, z["native"])
            current.save("service_chains", "averaged_bayes", q, expit(odds(z["native"]).mean(0)))
        native = author.load("tabsil", tag, ids, y)
        current.save("tabsil", "author", q, native)
        current.primary.add("tabsil_author")
    wrong = vote != y[rows]
    report, left = current.summary(eligible, wrong)
    _, g, count = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = count[g[rows]] == 1
    paid = roster(ids)[2][rows]
    report.update(
        prior=previous_report["remaining"],
        remaining=int((wrong & left).sum()),
        remaining_solo=int((wrong & left & solo).sum()),
        remaining_paid_solo=int((wrong & left & solo & paid).sum()),
    )
    assert report["remaining"] + report["any_native"]["fixed"] == report["prior"]
    return report, held, vote, left


if __name__ == "__main__":
    result, *_ = remaining()
    (author.REPORT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: result[k]
            for k in ("prior", "primary", "any_native", "remaining", "remaining_solo", "remaining_paid_solo")
        },
        flush=True,
    )
