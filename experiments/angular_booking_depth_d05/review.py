"""Independently solve the nonnegative quadratic program and replay the full competition export."""

from pathlib import Path
import json
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.angular_booking_depth_d05.run import RIDGE, OUT
from experiments.local_receipt_geometry_d05.run import forecast
from experiments.replicated_exclusion_d05.run import states
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256, validate_submission


def active_minimum(cloud):
    n = len(cloud)
    gram = cloud @ cloud.T + RIDGE * np.eye(n)
    w = np.full(n, 1 / n)
    active = np.ones(n, bool)
    for _ in range(4 * n):
        trial = np.zeros(n)
        trial[active] = np.linalg.solve(gram[np.ix_(active, active)], np.ones(active.sum()))
        trial /= trial.sum()
        bad = trial < -1e-12
        if bad.any():
            step = np.min(w[bad] / (w[bad] - trial[bad]))
            w += step * (trial - w)
            active &= w > 1e-12
            w[~active] = 0
            continue
        w = trial
        grad = gram @ w
        objective = w @ grad
        arg = int(np.argmin(grad))
        if objective - grad[arg] <= 1e-11:
            return max(0.0, objective - RIDGE / n)
        active[arg] = True
    raise RuntimeError("Active-set solution did not converge")


def measure(z, donors, y, ask):
    out = []
    for label in (0, 1):
        cloud = z[donors[y[donors] == label]]
        distance, index = cKDTree(cloud).query(z[ask], k=24)
        rays = (cloud[index] - z[ask, None]) / distance[:, :, None].clip(1e-12)
        out.append([active_minimum(r) for r in rays])
    real = np.column_stack(out)
    return real, real


def main():
    ids, y, parent, *_ = load_booking_conformity()
    version = "proposal_rank_first_angular_booking_depth"
    file = ART / version / "submission.csv"
    with tempfile.TemporaryDirectory() as tmp:
        q, old, new, _ = forecast("full", ids, y, states(ids), measure=measure, out=Path(tmp))
    np.testing.assert_array_equal(q, np.arange(len(y), len(ids)))
    p = replay(parent[q], old, new, 0.25, 1e-7)
    recomputed = pd.DataFrame(dict(PassengerId=ids[q], Transported=p >= 0.5)).to_csv(index=False).encode()
    check = validate_submission(file, ROOT / "data/official/test.csv")
    with np.load(OUT / "full.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_allclose(z["old"], old, atol=1e-12)
        saved = replay(parent[q], z["old"], z["native"], 0.25, 1e-7)
    np.testing.assert_array_equal((saved >= 0.5), pd.read_csv(file).Transported)
    matches = []
    paths = list((ROOT / "reports").glob("*/online_attempts/*.json"))
    for path in paths:
        receipt = json.loads(path.read_text())
        if receipt.get("file_sha256") == check["sha256"]:
            matches.append(receipt["submission_ref"])
    result = dict(
        reference=59376537,
        **check,
        independent_solver_equal_csv=recomputed == file.read_bytes(),
        independent_solver_different_decisions=int(((p >= 0.5) != (saved >= 0.5)).sum()),
        maximum_probability_difference=float(abs(p - saved).max()),
        changed_from_incumbent=int(((saved >= 0.5) != (parent[q] >= 0.5)).sum()),
        checked_prior_receipts=len(paths),
        identical_receipts=matches,
        model_sha256=sha256(ART / version / "prediction_packet.npz"),
    )
    (ROOT / "reports" / OUT.name / "export_review.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
