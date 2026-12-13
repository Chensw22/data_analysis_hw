"""Submit one verified export from its committed revision while unrelated training runs."""
import argparse
import fcntl
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from kaggle.api.kaggle_api_extended import KaggleApi
import pandas as pd
from requests.exceptions import ChunkedEncodingError, ConnectionError, Timeout

import kaggle_workflow as workflow
from rank_first_status import read_kaggle, scored_history

ROOT = Path(__file__).resolve().parent


def submission_limits():
    api = KaggleApi()
    api.authenticate()
    return json.loads(str(read_kaggle(api.competition_get_submission_limits, workflow.COMPETITION)))


def campaign_remaining(limits):
    # This campaign spans daily resets. The official total includes attempts
    # by other launchers or clients, even if no local score was recorded.
    policy = json.loads((ROOT / "reports/online_iteration_d14/authorization.json").read_text())
    used = limits["numTotal"] - policy["baseline_total"]
    if used < 0 or policy["competition"] != workflow.COMPETITION:
        raise ValueError("Unexpected competition or total for the active submission campaign.")
    return max(0, policy["maximum_new_submissions"] - used)


def wait_for_allowance(hours):
    deadline = time.monotonic() + 3600 * hours
    while True:
        try:
            limits = submission_limits()
            if limits["numAllowedNow"] > 0:
                return
            if limits.get("limitedByTotal"):
                raise RuntimeError("Kaggle reports a total submission limit.")
            print("Waiting for Kaggle's daily submission allowance.", flush=True)
        except (ChunkedEncodingError, ConnectionError, Timeout) as exc:
            print(f"Allowance read failed ({type(exc).__name__}).", flush=True)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("Daily allowance did not become available before the deadline.")
        time.sleep(min(900, remaining))


def result_notice(previous_best, score, remaining):
    lines = []
    if score > previous_best:
        lines.append(f"公开榜新高 {score:.3%}，上次最高 {previous_best:.3%}。")
    if remaining == 0:
        lines.append(f"今日提交次数已用完，主账号最高 {max(previous_best, score):.3%}。")
    return " ".join(lines)


def submit(name, model_filename, notice=None):
    if not re.fullmatch(r"proposal_[a-zA-Z0-9_]+", name) or Path(model_filename).name != model_filename:
        raise ValueError("Expected a proposal directory and local model filename.")
    base = ROOT / "artifacts" / name
    report = ROOT / "reports" / name
    digest = workflow.validate_submission(base/"submission.csv", ROOT/"data/raw/test.csv")["sha256"]
    releases = ROOT / "artifacts/online_releases"
    releases.mkdir(parents=True,exist_ok=True)
    stage = releases / name
    with (ROOT/"artifacts/online_iteration_20261117/submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for record in (ROOT/"reports").glob("*/online_attempts/*.json"):
            if json.loads(record.read_text()).get("file_sha256") == digest:
                raise ValueError("Duplicate competition export: " + str(record))
        if stage.exists():
            raise FileExistsError(f"Previous release exists; reconcile its attempt before reuse: {stage}")
        limits = submission_limits()
        print(limits,flush=True)
        if campaign_remaining(limits) == 0:
            raise ValueError("The ten-attempt campaign is exhausted.")
        if limits["numAllowedNow"] <= 0:
            raise ValueError("Official submission allowance exhausted.")
        api = KaggleApi()
        api.authenticate()
        previous_best = max(scored_history(api).values(), default=0.)
        revision = subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()
        subprocess.run(["git","clone","--quiet","--shared","--no-checkout",str(ROOT),str(stage)],check=True)
        subprocess.run(["git","checkout","--quiet","--detach",revision],cwd=stage,check=True)
        frozen = stage / "reports" / name
        m = json.loads((frozen/"manifest.json").read_text())
        if (m["sha256"] != digest or m["reload_difference"] != 0 or workflow.sha256(base/model_filename) != m["model_sha256"]):
            raise ValueError("Model, reload verification or submission differs from committed manifest.")
        for file in ["manifest.json","selection.json"]:
            if (base/file).read_bytes() != (frozen/file).read_bytes():
                raise ValueError(f"Uncommitted change to exported {file}")
        selection = json.loads((frozen/"selection.json").read_text())
        if selection.get("version") != m["version"]:
            raise ValueError("Export selection and manifest must name the same version.")
        p = pd.read_csv(base/"test_probabilities.csv")
        csv = pd.read_csv(base/"submission.csv")
        if not (p.PassengerId.equals(csv.PassengerId) and p.probability.between(0,1).all()
                and p.probability.equals(p.reload_probability) and (p.probability>=.5).equals(csv.Transported)):
            raise ValueError("Probability verification failed.")
        (stage/"artifacts").mkdir()
        (stage/"artifacts"/name).symlink_to(base, target_is_directory=True)
        (stage/"data/raw/test.csv").symlink_to(ROOT/"data/raw/test.csv")
        result = subprocess.run([sys.executable,str(stage/"kaggle_workflow.py"),"submit","--run",name,"--wait","120"],cwd=stage)
        attempts = list((frozen/"online_attempts").glob("*.json"))
        if len(attempts) != 1:
            raise RuntimeError(f"Reconcile release in {stage}; no automatic retry.")
        target = report/"online_attempts"
        target.mkdir(exist_ok=True)
        shutil.copy2(attempts[0],target/attempts[0].name)
        for log in (stage/"submission_logs").glob("*.log"):
            shutil.copy2(log,ROOT/"submission_logs"/log.name)
        record = json.loads(attempts[0].read_text())
        if result.returncode or record.get("evaluation",{}).get("Status") != "COMPLETE":
            raise RuntimeError(f"Preserved release in {stage}; reconcile via official status.")
        shutil.rmtree(stage)
        score = float(record["evaluation"]["Public Score"])
        remaining = submission_limits()["numAllowedNow"]
        message = result_notice(previous_best, score, remaining)
        if message:
            script = 'on run argv\n display notification (item 1 of argv) with title "Spaceship Titanic"\nend run'
            subprocess.run(["osascript", "-e", script, message], check=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal")
    parser.add_argument("model_filename")
    parser.add_argument("notice", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--wait-for-allowance", type=int, metavar="HOURS",
                        help="Wait for official daily quota before attempting this one export.")
    args = parser.parse_args()
    if args.wait_for_allowance is not None:
        if args.wait_for_allowance <= 0:
            parser.error("--wait-for-allowance requires a positive number of hours")
        wait_for_allowance(args.wait_for_allowance)
    submit(args.proposal,args.model_filename,args.notice)
