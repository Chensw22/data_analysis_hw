"""Rebuild the primary submission using cyclic edge projections and check all receipts."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from experiments.basket_dominance_projection_d06.run import ART, REPORT, geometry
from experiments.booking_party_matching_d06.export_secondary import features, history
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256, validate_submission
from scored_partner_incumbent import load

NAME = "proposal_rank_first_basket_dominance_query"


def cyclic(p, edges):
    value = p.copy()
    dual = np.zeros(len(edges))
    for cycle in range(4000):
        largest = 0.0
        for k, (a, b) in enumerate(edges):
            change = max(-dual[k], 0.5 * (value[a] - value[b]))
            dual[k] += change
            value[a] -= change
            value[b] += change
            largest = max(largest, abs(change))
        if largest < 1e-10:
            return value, cycle + 1
    raise RuntimeError("Cyclic projection did not converge")


def main():
    table, _, y, group, ids = features()
    real, _ = geometry(table, group)
    references = [load()[2], load(alternate=True)[2]]
    audits = {}
    for tag in ["full", *(a + str(k) for a in ("fold", "alt") for k in range(5))]:
        _, q = get_rows(tag)
        source = references[int(tag.startswith("alt"))][q]
        take = np.isin(real, q).all(1)
        index = np.full(len(ids), -1)
        index[q] = np.arange(len(q))
        solved, cycles = cyclic(source, index[real[take]])
        with np.load(ART / (tag + ".npz")) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["base"], source)
            projection = z["new"][0]
        error = float(np.max(abs(projection - solved)))
        assert error < 1e-6
        independent = expit(0.5 * logit(source) + 0.5 * logit(solved))
        principal = expit(0.5 * logit(source) + 0.5 * logit(projection))
        np.testing.assert_array_equal(principal >= 0.5, independent >= 0.5)
        audits[tag] = dict(
            cycles=cycles,
            max_probability_difference=error,
            hard_changes=int(((independent >= 0.5) != (source >= 0.5)).sum()),
        )
        if tag == "full":
            out = ART.parent / NAME
            csv = out / "submission.csv"
            manifest = validate_submission(csv, ROOT / "data/official/test.csv")
            assert manifest["rows"] == 4277
            submitted = pd.read_csv(csv)
            np.testing.assert_array_equal(submitted.PassengerId, ids[q])
            np.testing.assert_array_equal(submitted.Transported, independent >= 0.5)
            ledger = history(ids[q], independent >= 0.5)
            assert ledger["minimum_hamming_distance"] > 0
            audits["receipts"] = {
                k: ledger[k]
                for k in (
                    "as_of_utc",
                    "receipt_count",
                    "different_submitted_csv_hashes",
                    "minimum_hamming_distance",
                )
            }
            audits["manifest"] = manifest
            audits["packet_sha256"] = sha256(out / "prediction_packet.npz")
    (REPORT.parent / NAME / "reload.json").write_text(
        json.dumps(audits, indent=2) + "\n"
    )
    print(audits["manifest"], audits["receipts"], flush=True)


if __name__ == "__main__":
    main()
