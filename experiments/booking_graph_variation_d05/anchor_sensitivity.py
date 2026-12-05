"""Compare graph and balancing adjustments with each of four tied scored references."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from experiments.booking_graph_variation_d05.run import read as graph, REPORT
from experiments.directional_donor_balance_d05.evaluate import read as balance
from experiments.receipt_exception_d05.scored import load as exception
from experiments.subclass_evidence_d05.scored import load as difficulty
from experiments.receipt_pair_density_d05.scored import load as receipt
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import load_booking_conformity


def main():
    ids, y, base, known, late = load_booking_conformity()
    parents = {"59376537": base}
    for name, loader in (("59379002", exception), ("59382556", difficulty), ("59382812", receipt)):
        ii, yy, p, v, last = loader()
        for a, b in ((ii, ids), (yy, y), (v, known), (last, late)):
            np.testing.assert_array_equal(a, b)
        parents[name] = p
    results = dict(
        reference_score=0.83586,
        scope="The four tied forecasts share most model components and the same held rows.",
    )
    for name, reader in (("robust_graph", graph), ("balanced_votes", balance)):
        baseline = np.full(len(ids), np.nan)
        native = np.full((2, len(ids)), np.nan)
        full = name == "robust_graph"
        for tag in [*(f"fold{k}" for k in range(5)), *(["full"] if full else [])]:
            t, q = get_rows(tag)
            old, p, *_ = reader(tag, ids, y, t, q)
            baseline[q] = old[0] if old.ndim == 2 else old
            native[:, q] = p[0]
        runs = {}
        corrected = []
        changed = []
        harm = []
        test_changed = []
        for key, anchor in parents.items():
            adjusted = replay(anchor, baseline, native, 0.25, 1e-7)
            scores = {}
            for label, m in (("overall", known), ("later", late)):
                q = np.flatnonzero(m)
                scores[label] = {
                    arm: comparison(y[q], anchor[q], h[q])
                    for arm, h in zip(("real", "sham"), adjusted, strict=True)
                }
            q = np.flatnonzero(known)
            diff = (adjusted[0, q] >= 0.5) != (anchor[q] >= 0.5)
            changed.append(diff)
            corrected.append(diff & ((adjusted[0, q] >= 0.5) == y[q]))
            harm.append(diff & ((adjusted[0, q] >= 0.5) != y[q]))
            if full:
                q = np.arange(len(y), len(ids))
                tt = (adjusted[0, q] >= 0.5) != (anchor[q] >= 0.5)
                test_changed.append(tt)
                scores["changed_test"] = int(tt.sum())
            runs[key] = scores
        data = dict(
            parents=runs,
            corrected_for_all=int(np.all(corrected, axis=0).sum()),
            harmed_for_all=int(np.all(harm, axis=0).sum()),
            changed_for_any=int(np.any(changed, axis=0).sum()),
            changed_for_all=int(np.all(changed, axis=0).sum()),
        )
        if full:
            data.update(
                test_changed_for_all=int(np.all(test_changed, axis=0).sum()),
                test_changed_for_any=int(np.any(test_changed, axis=0).sum()),
            )
        results[name] = data
    (REPORT / "anchor_sensitivity.json").write_text(json.dumps(results, indent=2) + "\n")
    for name in ("robust_graph", "balanced_votes"):
        print(
            name,
            {
                k: [v["overall"][a]["net"] for a in ("real", "sham")]
                for k, v in results[name]["parents"].items()
            },
            flush=True,
        )


if __name__ == "__main__":
    main()
