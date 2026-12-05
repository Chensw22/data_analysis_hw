"""Reconcile the exact frozen receipt predictions with official submissions and saved experiments."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.joint_receipt_diffusion_d05.evaluate import FAMILY, forecast as joint
from experiments.receipt_heterogeneity_d05.evaluate import forecast as pattern
from experiments.tabicl_receipt_auth_d05.evaluate import forecast as tabicl
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def main():
    ids, y, parent, _, _ = load_booking_conformity()
    t, q = np.arange(len(y)), np.arange(len(y), len(ids))
    cases = {
        "proposal_rank_first_shared_service_association": pattern,
        "proposal_rank_first_shared_joint_receipt_diffusion": joint,
        "proposal_rank_first_tabicl_receipt_authenticity": tabicl,
    }
    official = {}
    for file in (ROOT / "reports").glob("*/online_attempts/*.json"):
        s = json.loads(file.read_text())
        if s.get("evaluation", {}).get("Status") == "COMPLETE":
            official[s["file_sha256"]] = dict(
                ref=s["submission_ref"],
                score=s["evaluation"]["Public Score"],
                receipt_sha256=sha256(file),
                run=s["run"],
            )
    out = {}
    for name, reader in cases.items():
        path = ART / name
        a, b = reader("full", ids, y, t, q)
        score = replay(parent[q], a, b[1, 0], 0.25, 1e-7)
        with np.load(path / "prediction_packet.npz") as z:
            for key, v in (
                ("ids", ids[q]),
                ("parent", parent[q]),
                ("old", a),
                ("new", b[1, 0]),
                ("weight", 0.25),
                ("clip", 1e-7),
            ):
                np.testing.assert_array_equal(z[key], v)
        csv = pd.read_csv(path / "submission.csv")
        np.testing.assert_array_equal(csv.PassengerId, ids[q])
        np.testing.assert_array_equal(csv.Transported, score >= 0.5)
        m = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
        assert (
            m["rows"] == len(q)
            and m["reload_difference"] == 0
            and m["sha256"] == sha256(path / "submission.csv")
            and m["model_sha256"] == sha256(path / "prediction_packet.npz")
        )
        record = official.get(m["sha256"])
        if record:
            assert (ART / record["run"] / "submission.csv").read_bytes() == (
                path / "submission.csv"
            ).read_bytes()
        out[name] = dict(
            csv_sha256=m["sha256"],
            packet_sha256=m["model_sha256"],
            changed=m["changed"],
            replayed_rows=len(q),
            official_match=record,
        )
    out["selection_note"] = (
        "The frozen tree and joint-diffusion exports have identical decisions. The TabICL confirmation gained one held decision; its augmented-binary comparison lost nine overall and its two-baseline comparison lost one on the later fold. Its one-change export is retained locally. Each continuous prediction packet remains replayable."
    )
    (ROOT / "reports" / FAMILY / "exports.json").write_text(json.dumps(out, indent=2) + "\n")
    print(
        [(k, v["changed"], v["official_match"] is not None) for k, v in out.items() if isinstance(v, dict)],
        flush=True,
    )


if __name__ == "__main__":
    main()
