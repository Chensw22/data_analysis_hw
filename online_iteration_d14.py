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
    expected = policy["baseline_score"]
    for step in policy["steps"]:
        if (
            status["goal_first_met"]
            or status["submissions_available"] < 1
            or status["best_public_score"] != expected
        ):
            break
        verify(step)
        name = step["proposal"]
        submit(name, "d14", notify_before=False)
        result = json.loads((REPORT / "attempts" / f"{name}.json").read_text())
        status = refresh()
        if result["state"] != "complete" or result["evaluation"]["Status"] != "COMPLETE":
            break
        score = float(result["evaluation"]["Public Score"])
        if score <= expected or status["best_ref"] != result["evaluation"]["Submission Ref"]:
            break
        expected = score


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
