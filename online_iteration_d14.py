"""Use a short score-conditional queue on December 14. Checking is local and does not submit."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import subprocess
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from kaggle_workflow import sha256, validate_submission
from online_iteration_d11 import replay, submit
from rank_first_status import main as refresh
from submit_committed_export import campaign_remaining

ROOT = Path(__file__).resolve().parent
REPORT = ROOT / "reports/online_iteration_d14"
POLICY = REPORT / "authorization.json"


def verify(step):
    name = step["proposal"]
    base = ROOT / "artifacts" / name
    manifest = json.loads((base / "manifest.json").read_text())
    for file in ("manifest.json", "selection.json"):
        committed = subprocess.check_output(["git", "show", f"HEAD:reports/{name}/{file}"], cwd=ROOT)
        if (
            committed != (base / file).read_bytes()
            or committed != (ROOT / "reports" / name / file).read_bytes()
        ):
            raise ValueError(f"Uncommitted report for {name}")
    check = validate_submission(base / "submission.csv", ROOT / "data/official/test.csv")
    packet = base / "prediction_packet.npz"
    if not check["sha256"] == manifest["sha256"] == step["sha256"]:
        raise ValueError(f"CSV changed for {name}")
    if sha256(packet) != manifest["model_sha256"]:
        raise ValueError(f"Packet changed for {name}")
    labels = pd.read_csv(base / "submission.csv")
    with np.load(packet) as data:
        np.testing.assert_array_equal(data["ids"], labels.PassengerId)
        np.testing.assert_array_equal(replay(data) >= 0.5, labels.Transported)


def scheduled(policy, now):
    due = datetime.fromisoformat(policy["scheduled_for"])
    if policy["state"] != "scheduled" or now.date() != due.date() or now < due:
        return
    committed = subprocess.check_output(
        ["git", "show", "HEAD:reports/online_iteration_d14/authorization.json"], cwd=ROOT
    )
    if committed != POLICY.read_bytes():
        raise ValueError("Queue changed since commit")
    if any((REPORT / "attempts").glob("*.json")):
        return
    status = refresh()
    if (
        status["best_public_score"] != policy["baseline_score"]
        or status["best_ref"] != policy["baseline_ref"]
    ):
        return
    for index, step in enumerate(policy["steps"]):
        limits = status["limits"]
        expected = policy["baseline_total"] + index
        if (
            status["goal_first_met"]
            or status["submissions_available"] < 1
            or status["scored_submissions"] != expected
            or limits["numTotal"] != expected
            or campaign_remaining(limits) < 1
        ):
            return
        verify(step)
        name = step["proposal"]
        submit(name, "d14", notify_before=False)
        result = json.loads((REPORT / "attempts" / f"{name}.json").read_text())
        previous = status
        status = refresh()
        if (
            result["state"] != "complete"
            or result["evaluation"]["Status"] != "COMPLETE"
            or result["sha256"] != step["sha256"]
            or result["proposal"] != name
        ):
            return
        score = float(result["evaluation"]["Public Score"])
        if not 0 <= score <= previous["best_public_score"]:
            return
        if status["best_public_score"] != previous["best_public_score"]:
            return
        if status["best_ref"] != previous["best_ref"]:
            # Official history can list the new tied submission first.
            if (
                score != previous["best_public_score"]
                or status["best_ref"] != result["evaluation"]["Submission Ref"]
            ):
                return


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--scheduled", action="store_true")
    config = json.loads(POLICY.read_text())
    if cli.parse_args().scheduled:
        scheduled(config, datetime.now(ZoneInfo("Asia/Shanghai")))
    else:
        for step in config["steps"]:
            verify(step)
            print("Verified", step["proposal"])
