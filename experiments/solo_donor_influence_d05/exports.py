"""Rebuild full solo predictions from training-run outputs and reconcile previous receipts."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from kaggle_workflow import sha256, validate_submission
from scored_context_incumbent import ART, load_booking_conformity
from experiments.solo_donor_influence_d05.evaluate import REPORT, read
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay


def main():
    cases = [("target", "rank_first_solo_target_influence", read)]
    if (ROOT / "reports/proposal_rank_first_pooled_solo_target_influence/manifest.json").is_file():
        from experiments.solo_donor_influence_d05.pool_readout import read as pooled

        cases.append(("pooled", "rank_first_pooled_solo_target_influence", pooled))
    ids, y, parent, _, _ = load_booking_conformity()
    _, inv, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = n[inv]
    q = np.arange(len(y), len(ids))
    history = {}
    for file in (ROOT / "reports").glob("*/online_attempts/*.json"):
        r = json.loads(file.read_text())
        if r.get("evaluation", {}).get("Status") == "COMPLETE":
            history.setdefault(r["file_sha256"], []).append((file, r))
    records = {}
    for kind, version, reader in cases:
        run = "proposal_" + version
        folder = ART / run
        csv = folder / "submission.csv"
        packet = folder / "prediction_packet.npz"
        meta = json.loads((ROOT / "reports" / run / "manifest.json").read_text())
        assert meta["sha256"] == validate_submission(csv, ROOT / "data/official/test.csv")["sha256"]
        assert meta["model_sha256"] == sha256(packet) and meta["rows"] == len(q) == 4277
        ix, a, b, _ = reader("full", kind, ids, y, np.arange(len(y)), q, size)
        with np.load(packet) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["parent"], parent[q])
            frozen = replay(z["parent"], z["old"], z["new"], z["weight"].item(), z["clip"].item())
        raw = parent[q].copy()
        raw[ix - len(y)] = replay(parent[ix], a, b[0, 0], 0.25, 1e-7)
        np.testing.assert_allclose(frozen, raw, rtol=0, atol=3e-16)
        pred = pd.read_csv(csv)
        np.testing.assert_array_equal(pred.PassengerId, ids[q])
        np.testing.assert_array_equal(pred.Transported, raw >= 0.5)
        old = raw >= 0.5
        matches = []
        for file, r in history.get(meta["sha256"], []):
            if r["run"] == run:
                continue
            assert (ART / r["run"] / "submission.csv").read_bytes() == csv.read_bytes()
            matches.append(
                dict(ref=r["submission_ref"], score=r["evaluation"]["Public Score"], receipt=sha256(file))
            )
        records[run] = dict(
            rows=len(q),
            eligible=len(ix),
            changed=int((old != (parent[q] >= 0.5)).sum()),
            sha256=meta["sha256"],
            packet=sha256(packet),
            previous_identical=matches,
        )
    (REPORT / "export_replay.json").write_text(json.dumps(records, indent=2) + "\n")
    print({k: (v["changed"], len(v["previous_identical"])) for k, v in records.items()}, flush=True)


if __name__ == "__main__":
    main()
