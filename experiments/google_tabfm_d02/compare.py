"""Assess a fixed equal-logit blend of the full-context four-member classifiers."""
import json
from pathlib import Path

import numpy as np
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]


def run():
    artifacts = ROOT / "artifacts"
    with np.load(artifacts / "tabfm_1_1_d02/mps_members4_context7659_query1033.npz") as z:
        ids, p = z["ids"], z["prediction"]
    with np.load(artifacts / "dec02_audit_exact_profile_donors/aligned.npz") as z:
        mask = np.flatnonzero(z["later"])
        np.testing.assert_array_equal(ids, z["ids"][mask])
        y, old = z["y"][mask], z["parent"][mask]
    with np.load(artifacts / "causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"][mask])
        q = z["causilo_full"][mask]
    primary = logit(q.clip(1e-8, 1 - 1e-8)) + np.where(old, np.log(2), -np.log(2))
    tabfm = logit(p.clip(1e-8, 1 - 1e-8))
    combined = (primary + tabfm) / 2
    score = {}
    for name, raw in (("public_59254610", primary), ("tabfm", tabfm), ("equal_logit", combined)):
        correct = (raw >= 0) == y
        old_correct = (primary >= 0) == y
        score[name] = dict(correct=int(correct.sum()), rows=len(y),
                           fixed=int((correct & ~old_correct).sum()), harmed=int((~correct & old_correct).sum()),
                           log_loss=float(np.logaddexp(0, np.where(y, -raw, raw)).mean()))
    report = ROOT / "reports/google_tabfm_1_1_d02/equal_logit_later.json"
    report.write_text(json.dumps(score, indent=2) + "\n")
    print(score)


if __name__ == "__main__":
    run()
