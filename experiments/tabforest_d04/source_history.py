"""Check all published author branches for the final normalization in the released checkpoint."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/tabforest_d04"
BASE = "https://api.github.com/repos/FelixdenBreejen/TabForestPFN"
RAW = "https://raw.githubusercontent.com/FelixdenBreejen/TabForestPFN"
FILE = "tabularbench/models/foundation/foundation_transformer.py"


def get(url, **kwargs):
    response = requests.get(url, timeout=35, **kwargs)
    response.raise_for_status()
    return response


def main():
    branches = {b["name"]: b["commit"]["sha"] for b in get(BASE+"/branches", params={"per_page":100}).json()}
    revisions = {}
    for name, ref in branches.items():
        commits = get(BASE+"/commits", params={"path":FILE, "sha":ref, "per_page":100}).json()
        assert len(commits) < 100
        for commit in commits:
            revisions.setdefault(commit["sha"], []).append(name)
    def read(item):
        revision, refs = item
        url = f"{RAW}/{revision}/{FILE}"
        response = requests.get(url, timeout=35)
        if response.status_code == 404:
            return dict(revision=revision, branches=refs, deleted=True)
        response.raise_for_status()
        src = response.text
        return dict(revision=revision, branches=refs, sha256=sha256(response.content).hexdigest(),
                    final_norm=[line.strip() for line in src.splitlines() if "final_layer_norm" in line],
                    final_linear1=[line.strip() for line in src.splitlines() if "self.final_layer1 =" in line])
    with ThreadPoolExecutor(6) as pool:
        versions = list(pool.map(read, revisions.items()))
    report = dict(branches=branches, source=FILE, versions=versions,
                  found=[v["revision"] for v in versions if v.get("final_norm")],
                  source_urls=[BASE+"/branches",BASE+"/commits",RAW+"/{revision}/"+FILE])
    OUT.mkdir(exist_ok=True)
    (OUT/"source_history.json").write_text(json.dumps(report, indent=2)+"\n")
    print(len(revisions), report["found"])


if __name__ == "__main__":
    main()
