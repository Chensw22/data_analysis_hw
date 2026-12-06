"""Audit stored directed graphs and replay each tree on the 0.83633 reference."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, logit
from experiments.causilo_full_control_d03.run import comparison
from experiments.tabcausal_blanket_d06.run import ART, REPORT, ARMS, split_weights
from scored_partner_incumbent import load
from kaggle_workflow import sha256


def main():
    results = json.loads((REPORT / "results.json").read_text())
    report = {"reference": "59446939"}
    for alternate, prefix in ((False, "fold"), (True, "alt")):
        ids, y, base, mask, late = load(alternate=alternate)
        predictions = np.full((3, len(y)), np.nan)
        diffs = []
        same_order = []
        for tag, digest in results[prefix]["files"].items():
            path = ART / (tag + ".npz")
            assert sha256(path) == digest
            with np.load(path) as z:
                q, t = z["q"], z["t"]
                np.testing.assert_array_equal(ids[q], z["ids"])
                np.testing.assert_array_equal(y[t], z["training"])
                assert not np.isin(ids[q].astype("U4"), ids[t].astype("U4")).any()
                assert np.unique(ids[z["panels"]].astype("U4")).size == 1024
                real, fake = z["matrix"].mean(0)
                np.testing.assert_array_equal(z["weights"][1:], [split_weights(a) for a in (real, real.T, fake)])
                delta = logit(z["p"][1:]) - logit(z["p"][0])
                predictions[:, q] = expit(logit(base[q]) + .25 * delta)
                graph = z["matrix"][0, 0]
                diffs.append(float(np.max(np.abs(graph - z["permuted"]))))
                same_order.append(int(np.sum(split_weights(graph) == split_weights(z["permuted"]))))
        np.testing.assert_array_equal(np.isfinite(predictions[0]), mask)
        report[prefix] = {s: {k: comparison(y[m], base[:len(y)][m], p[m]) for k, p in zip(ARMS, predictions)}
                          for s, m in (("overall", mask), ("later", late))}
        report[prefix].update(column_permutation_max_differences=diffs, identical_feature_ranks=same_order)
    (REPORT / "ref59446939.json").write_text(json.dumps(report, indent=2) + "\n")
    print([(k, report[k]["overall"]["real"]["net"]) for k in ("fold", "alt")])


if __name__ == "__main__":
    main()
