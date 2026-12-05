"""Evaluate the native Bayes classifier and held bill likelihood without the tree reference."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import logsumexp, expit
from sklearn.metrics import log_loss
from experiments.service_chain_likelihood_d05.run import (
    OUT,
    REPORT,
    odds,
    read,
    get_rows,
    load_booking_conformity,
)


def main():
    ids, y, _, known, _ = load_booking_conformity()
    pred = np.full((2, 2, len(y)), np.nan)
    lik = pred.copy()
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        read(tag, ids, y, t, q)
        with np.load(OUT / f"{tag}.npz") as z:
            pred[:, :, q] = expit(odds(z["native"]).mean(0))
            law = logsumexp(z["conditional_log_density"], axis=0) - np.log(2)
            for c in (0, 1):
                take = y[q] == c
                lik[:, :, q[take]] = law[:, c][:, :, take]
    np.testing.assert_array_equal(np.isfinite(pred), np.broadcast_to(known, pred.shape))
    np.testing.assert_array_equal(np.isfinite(lik), np.broadcast_to(known, lik.shape))
    np.testing.assert_array_equal(pred[0, 0, known], pred[1, 0, known])
    result = {}
    for i, arm in enumerate(("real", "shuffled")):
        result[arm] = {}
        for j, name in enumerate(("independent", "all_orders")):
            p = pred[i, j, known]
            result[arm][name] = dict(
                rows=len(p),
                correct=int(((p >= 0.5) == y[known]).sum()),
                transport_log_loss=float(log_loss(y[known], p)),
                mean_bill_log_likelihood=float(lik[i, j, known].mean()),
            )
    (REPORT / "native_densities.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
