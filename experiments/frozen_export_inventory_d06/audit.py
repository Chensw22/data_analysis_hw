"""Reconcile the frozen proposal inventory and replay unmatched exports using only local forecasts."""
import csv
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256 as digest
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.solo_bill_matching_d05.evaluate import read, roster
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.tabicl_receipt_auth_d05.evaluate import forecast
from experiments.receipt_index_directions_d05.run import get_rows
from kaggle_workflow import sha256

REPORT = ROOT / "reports"
ART = ROOT / "artifacts"
DEST = REPORT / "frozen_export_inventory_d06" / "review.json"
FOURTH = "59382812"
CUTOFF = datetime.fromisoformat("2026-12-06T13:56:55.147888+00:00")
CANDIDATES = ("proposal_rank_first_solo_receipt_matching", "proposal_rank_first_tabicl_receipt_authenticity")


def read_json(file):
    return json.loads(file.read_text())


def decisions(file, ids):
    with file.open(newline="") as f:
        r = csv.DictReader(f)
        assert r.fieldnames == ["PassengerId", "Transported"]
        data = list(r)
    assert len(data) == len(ids) == 4277
    vals = {"true": 1, "false": 0, "1": 1, "0": 0}
    labels = {row["PassengerId"]: vals[row["Transported"].lower()] for row in data}
    assert len(labels) == len(ids)
    return np.array([labels[x] for x in ids], dtype=np.uint8)


def hits(truth, a, b):
    good, now = (a >= .5) == truth, (b >= .5) == truth
    fixed, harmed = int((~good & now).sum()), int((good & ~now).sum())
    return dict(rows=len(truth), correct_before=int(good.sum()), correct_after=int(now.sum()),
                fixed=fixed, harmed=harmed, net=fixed - harmed)


def inventory(ids, cutoff):
    reviews = (read_json(p) for p in sorted(REPORT.glob("**/online_attempts/*.json")))
    receipts = [r for r in reviews if datetime.fromisoformat(r["started_at_utc"]) <= cutoff]
    assert all(r["state"] == "submitted" and r["evaluation"]["Status"] == "COMPLETE" for r in receipts)
    stage = datetime.fromisoformat(next(r["last_checked_at_utc"] for r in receipts if r["submission_ref"] == FOURTH))
    official = {}
    for r in receipts:
        file = ART / r["run"] / "submission.csv"
        assert sha256(file) == r["file_sha256"]
        key = digest(decisions(file, ids).tobytes()).hexdigest()
        official.setdefault(key, []).append(r["submission_ref"])
    selection = {f.parent.name for f in REPORT.glob("proposal_*/selection.json") if f.stat().st_mtime <= cutoff.timestamp()}
    manifests = [f for f in sorted(REPORT.glob("proposal_*/manifest.json")) if f.stat().st_mtime <= cutoff.timestamp()]
    assert selection == {f.parent.name for f in manifests}
    coverage, stage_rows = Counter(), []
    own = {r["run"] for r in receipts}
    for f in manifests:
        m, name = read_json(f), f.parent.name
        file = ART / name / "submission.csv"
        p = decisions(file, ids)
        key = digest(p.tobytes()).hexdigest()
        assert m["rows"] == 4277 and sha256(file) == m["sha256"]
        match = official.get(key, [])
        disposition = "submitted_by_same_name" if name in own else "matches_submitted_decisions" if match else "unique_offline"
        coverage[disposition] += 1
        if f.stat().st_mtime >= stage.timestamp():
            row = dict(proposal=name, status=disposition, refs=match)
            if disposition == "unique_offline":
                frozen = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc)
                later_submissions = sorted((r["started_at_utc"], r["submission_ref"]) for r in receipts
                                           if frozen < datetime.fromisoformat(r["started_at_utc"]) <= cutoff
                                           and datetime.fromisoformat(r["started_at_utc"]).date() == frozen.date())
                row.update(frozen_utc=frozen.isoformat(), later_submissions_same_utc_day=[ref for _, ref in later_submissions])
            stage_rows.append(row)
    return dict(as_of_utc=cutoff.isoformat(), stage_from_utc=stage.isoformat(),
                boundary="Fourth constituent's first locally recorded completed evaluation. Export time is manifest filesystem mtime.",
                population="Local reports/proposal_*/manifest.json and selection.json, matching local artifacts CSV, plus reports/**/online_attempts/*.json. No external passenger predictions.",
                manifests=len(manifests), selections=len(selection), complete_local_receipts=len(receipts),
                receipt_label_vectors=len(official), all_eras=dict(coverage), stage=stage_rows), official


def audit_candidate(name, data, official):
    ids, y, members, known, late = data
    parent, center = members[0], members.mean(0)
    n = len(y)
    current = np.full((3, n), np.nan)
    _, index, size = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    eligible = (size[index] == 1) & roster(ids)[2]
    report = read_json(REPORT / name / "selection.json")
    for tag in (*[f"fold{k}" for k in range(5)], "full"):
        t, q = get_rows(tag)
        assert not set(ids[t].astype("U4")) & set(ids[q].astype("U4"))
        if name == CANDIDATES[0]:
            ix, a, b, *_ = read(tag, ids, y, t, q, eligible)
            pos = np.searchsorted(q, ix)
            np.testing.assert_array_equal(q[pos], ix)
            old = parent[q].copy()
            new = np.tile(old, (2, 1))
            old[pos] = a[0]
            new[:, pos] = b[0]
            # Native shuffled data have their own independent-matching reference.
            control_old = parent[q].copy()
            control_old[pos] = a[1]
            method, arm = "shared", "real"
        else:
            old, estimates = forecast(tag, ids, y, t, q)
            new = estimates[1]
            control_old = old
            method, arm = "shared", "true"
        scores = np.stack([replay(parent[q], old, new[0], .25, 1e-7),
                           replay(center[q], old, new[0], .25, 1e-7),
                           replay(center[q], control_old, new[1], .25, 1e-7)])
        if tag != "full":
            current[:, q] = scores
            continue
        base = ART / name
        with np.load(base / "prediction_packet.npz") as packet:
            for k, v in (("parent", parent[q]), ("ids", ids[q]), ("old", old), ("new", new[0]), ("clip", 1e-7), ("weight", .25)):
                np.testing.assert_array_equal(packet[k], v)
        m = read_json(REPORT / name / "manifest.json")
        assert m["model_sha256"] == sha256(base / "prediction_packet.npz")
        assert m["sha256"] == sha256(base / "submission.csv")
        np.testing.assert_array_equal(scores[0] >= .5, decisions(base / "submission.csv", ids[q]))
        test = dict(rows=len(q), frozen_csv_sha256=m["sha256"], frozen_packet_sha256=m["model_sha256"],
                    different_from_59425633=int(((scores[0] >= .5) != (center[q] >= .5)).sum()),
                    rebased_different_from_59425633=int(((scores[1] >= .5) != (center[q] >= .5)).sum()),
                    rebased_identical_to=official.get(digest(np.uint8(scores[1] >= .5).tobytes()).hexdigest(), []))
    np.testing.assert_array_equal(np.isfinite(current), np.broadcast_to(known, current.shape))
    def measure(mask):
        baseline = center[:n][mask]
        return {label: hits(y[mask], baseline, score[mask]) for label, score in
                zip(("frozen_vs_59425633", "same_increment_on_59425633", "placebo_increment_on_59425633"), current)}
    prior = hits(y[known], parent[:n][known], current[0, known])
    for key, val in prior.items():
        assert report["overall"][method][arm]["transfer"][key] == val
    return dict(original_reference=59376537, original_reference_replay=prior, overall=measure(known), last_fold=measure(late),
                full=test, second_booking_partition="No original independent-partition forecast for this frozen recipe.")


def main():
    data = load_members()
    report, official = inventory(data[0][len(data[1]):], CUTOFF)
    unique = sorted(i["proposal"] for i in report["stage"] if i["status"] == "unique_offline")
    assert unique == sorted(CANDIDATES), unique
    report["replay"] = {n: audit_candidate(n, data, official) for n in unique}
    follow = read_json(REPORT / "solo_bill_matching_d05/release_review.json")
    report["replay"][CANDIDATES[0]]["original_reference_replication"] = follow["experiments"]
    other = read_json(REPORT / "tabicl_receipt_auth_d05/binary.json")
    report["replay"][CANDIDATES[1]]["original_reference_followup"] = {
        k: {m: other[k][m]["true"]["transfer"]["net"] for m in other[k]} for k in ("overall", "later")}
    report["followup_records"] = ["reports/solo_bill_matching_d05/release_review.json",
                                 "reports/tabicl_receipt_auth_d05/binary.json", "reports/joint_receipt_diffusion_d05/exports.json"]
    report["decision"] = "No frozen file qualifies. Both unmatched files originally used 59376537. Each follow-up recorded a substantive failure; the audit found no supporting evidence of a quota-only hold. Applying their increment to a different baseline is a diagnostic and does not validate the original CSV."
    DEST.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
