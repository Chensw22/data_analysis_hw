"""Reconstruct the exported decisions with sparse Newton solves and check prior competition receipts."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import cg
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.run import RIDGE, WIDTHS, REPORT, graph, data
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256, validate_submission


def newton(B, w, eta, target, mass, width):
    x = np.zeros(len(eta))

    def objective(v):
        pred = eta + v
        diff = B @ v
        graph_cost = 0.5 * diff**2 if width is None else diff**2 / (1 + np.hypot(1, diff / width))
        return mass @ (np.logaddexp(0, pred) - target * pred) + 0.5 * RIDGE * (v @ v) + w @ graph_cost

    for _ in range(50):
        p = expit(eta + x)
        difference = B @ x
        slope = np.ones(len(w)) if width is None else 1 / np.hypot(1, difference / width)
        grad = mass * (p - target) + RIDGE * x + B.T @ (w * slope * difference)
        if np.max(abs(grad)) < 1e-8:
            return x
        hess = B.T @ diags(w * slope**3) @ B + diags(RIDGE + mass * p * (1 - p))
        step, info = cg(hess, grad, rtol=1e-10, atol=1e-12, maxiter=600)
        assert info == 0
        old = objective(x)
        scale = 1.0
        while objective(x - scale * step) > old - 1e-4 * scale * (grad @ step) + 2e-12:
            scale *= 0.5
            if scale < 1e-9:
                raise RuntimeError("No descent in graph Newton solve")
        x -= scale * step
    raise RuntimeError("Independent graph solve did not converge")


def main():
    ids, y, champ, *_ = load_booking_conformity()
    t, q, z, *_, eta, _ = data("full", ids, y)
    ix = np.r_[t, q]
    g = ids[ix].astype("U4")
    _, group = np.unique(g, return_inverse=True)
    l, r, w = graph(z[ix], group)
    rid = np.arange(len(l))
    B = coo_matrix(
        (np.r_[np.ones(len(l)), -np.ones(len(r))], (np.tile(rid, 2), np.r_[l, r])), shape=(len(l), len(ix))
    ).tocsr()
    mass = np.zeros(len(ix))
    target = np.zeros(len(ix))
    _, inverse, size = np.unique(g[: len(t)], return_inverse=True, return_counts=True)
    target[: len(t)] = y[t]
    mass[: len(t)] = 1 / size[inverse]
    ordinary, narrow, wide = [
        newton(B, w, eta[ix], target, mass, width)[len(t) :] for width in (None, *WIDTHS)
    ]
    prediction = replay(champ[q], expit(eta[q] + ordinary), expit(eta[q] + (narrow + wide) / 2), 0.25, 1e-7)
    name = "proposal_rank_first_booking_graph_variation"
    export = ART / name
    csv = export / "submission.csv"
    restored = (
        pd.DataFrame(dict(PassengerId=ids[q], Transported=prediction >= 0.5)).to_csv(index=False).encode()
    )
    check = validate_submission(csv, ROOT / "data/official/test.csv")
    stored = pd.read_csv(export / "test_probabilities.csv")
    np.testing.assert_array_equal(stored.PassengerId, ids[q])
    np.testing.assert_allclose(stored.probability, prediction, atol=1.5e-5, rtol=0)
    assert restored == csv.read_bytes()
    receipts = [json.loads(p.read_text()) for p in (ROOT / "reports").glob("*/online_attempts/*.json")]
    report = dict(
        reference=59376537,
        **check,
        comparison="Sparse Newton with conjugate-gradient linear solves versus the original L-BFGS vertex estimates.",
        equal_csv_bytes=True,
        maximum_probability_difference=float(np.max(abs(prediction - stored.probability))),
        changed_from_incumbent=int(((prediction >= 0.5) != (champ[q] >= 0.5)).sum()),
        checked_prior_receipts=len(receipts),
        identical_receipts=[
            a.get("submission_ref") for a in receipts if a.get("file_sha256") == check["sha256"]
        ],
        packet_sha256=sha256(export / "prediction_packet.npz"),
    )
    (REPORT / "export_review.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
