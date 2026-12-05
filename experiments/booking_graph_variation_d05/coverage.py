"""Measure new native forecasts on previously unanimous held predictions, with a separate repartition."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.independent_booking_partition_d05.coverage import Ballots, remaining as previous
from experiments.manifest_coalition_interactions_d05 import run as coalitions
from experiments.booking_graph_variation_d05 import run as robust
from experiments.crossfit_graph_conductance_d05 import run as cut
from experiments.booking_latent_forest_d05 import run as forest
from experiments.receipt_cross_partials_d05 import run as partials
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.receipt_index_directions_d05.run import roster, get_rows
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/booking_graph_variation_d05"
SPLIT = ART / "independent_booking_partition_d05"


def remaining():
    prior, held_ids, vote, eligible = previous()
    ids, y, _, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(ids[rows], held_ids)
    orig = Ballots(rows, vote)
    alt = Ballots(rows, vote)
    paid = roster(ids)[2]
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        for name, mod in (
            ("coalitions", coalitions),
            ("robust_graph", robust),
            ("crossfit_edges", cut),
            ("latent_forest", forest),
            ("receipt_signs", partials),
        ):
            b, p = mod.read(tag, ids, y, t, q)
            m = paid[q] if name == "receipt_signs" else np.ones(len(q), bool)
            orig.both(name, q[m], b[..., m], p[..., m])
            with np.load(mod.OUT / f"{tag}.npz") as z:
                raw = z["p"]
                if name == "receipt_signs":
                    orig.save(name, "raw", q[m], raw)
                elif name == "coalitions":
                    orig.save(name, "raw", q, raw)
        tag = f"alt{k}"
        t, q = get_rows(tag)
        m = known[q]
        b, p = robust.read(tag, ids, y, t, q)
        alt.both("robust_graph", q[m], b[..., m], p[..., m])
        with np.load(SPLIT / f"fold{k}.npz") as a, np.load(SPLIT / f"fold{k}_context_reference.npz") as b:
            np.testing.assert_array_equal(a["ids"], ids[q])
            np.testing.assert_array_equal(b["ids"], ids[q])
            assert b["source"].item() == sha256(SPLIT / f"fold{k}.npz")
            heads = np.stack([a["regional"], a["tree"], b["causal"], b["tree"]])[:, m]
            alt.save(
                "four_reference", "native", q[m], np.stack([heads[2], heads[3], expit(odds(heads).mean(0))])
            )
    wrong = y[rows] != vote
    report, left = orig.summary(eligible, wrong)
    report["independent_on_prior"] = alt.summary(eligible, wrong)[0]
    report["independent_on_remaining"] = alt.summary(left, wrong)[0]
    _, g, sz = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    solo = sz[g[rows]] == 1
    report.update(
        prior=prior["remaining"],
        remaining=int((left & wrong).sum()),
        remaining_solo=int((left & wrong & solo).sum()),
        remaining_paid_solo=int((left & wrong & solo & paid[rows]).sum()),
    )
    assert report["prior"] == report["remaining"] + report["any_native"]["fixed"]
    return report, held_ids, vote, left


if __name__ == "__main__":
    result, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {
            k: result[k]
            for k in ("prior", "any_native", "primary", "remaining", "remaining_solo", "remaining_paid_solo")
        }
    )
