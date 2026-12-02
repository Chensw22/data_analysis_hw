"""Count repairs and damage when two independently pretrained classifiers agree."""

import json
import sys
from pathlib import Path

import numpy as np


def compare(causilo_version):
    root = Path(__file__).resolve().parents[2]
    with np.load(root / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        ids, truth, baseline = z["ids"], z["y"], z["parent"]
        masks = {key: z[key] for key in ("known", "early", "later")}
    prob = []
    for name in ("lightpfn", causilo_version):
        with np.load(root / f"artifacts/{name}_d02/aligned.npz") as z:
            np.testing.assert_array_equal(ids, z["ids"])
            prob.append(z[name])
    prob = np.stack(prob)
    count = len(truth)
    agreed = ((prob > 0.5) != baseline).all(0)
    confident = (abs(prob - 0.5) >= 0.3).all(0)
    report = {}
    for rule, change in {"agree": agreed, "agree_with_80_percent": agreed & confident}.items():
        results = {"test_changes": int(change[count:].sum())}
        for pop, select in masks.items():
            changed = select & change[:count]
            was_wrong = baseline[:count] != truth
            results[pop] = {"rows": int(select.sum()), "rescued": int((changed & was_wrong).sum()),
                            "damaged": int((changed & ~was_wrong).sum())}
        report[rule] = results
    destination = root / f"reports/{causilo_version}_d02/paired_dissent.json"
    destination.write_text(json.dumps(report,indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    compare(sys.argv[1] if len(sys.argv) > 1 else "causilo")
