"""Run the frozen December 6 submission once, including after a same-day delayed wake."""

from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from kaggle_workflow import sha256
from rank_first_status import main as refresh
from submit_committed_export import submit


def main():
    config = json.loads((ROOT / "reports/booking_graph_variation_d05/morning_release.json").read_text())
    due = datetime.fromisoformat(config["scheduled_for"])
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    name = config["proposal"]
    manifest_file = f"reports/{name}/manifest.json"
    signed = json.loads(subprocess.check_output(["/usr/bin/git", "show", f"HEAD:{manifest_file}"], cwd=ROOT))
    model = config["model_filename"]
    root = ROOT / "artifacts" / name
    if sha256(root / "submission.csv") != signed["sha256"] or signed["sha256"] != config["csv_sha256"]:
        raise ValueError("CSV differs from the scheduled release")
    if sha256(root / model) != signed["model_sha256"] or signed["model_sha256"] != config["model_sha256"]:
        raise ValueError("Model packet differs from the scheduled release")
    if now < due:
        print("Ready, scheduled for", due.isoformat(), flush=True)
        return
    if now.date() != due.date():
        return
    for receipt in (ROOT / "reports").glob("*/online_attempts/*.json"):
        record = json.loads(receipt.read_text())
        if record.get("file_sha256") == signed["sha256"]:
            print("Existing attempt", record.get("submission_ref"), record.get("state"), flush=True)
            return
    submit(name, model)
    refresh()


if __name__ == "__main__":
    main()
