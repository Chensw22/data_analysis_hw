"""Fetch the original author branch, checking each retained file against its pinned git object."""
from hashlib import sha1, sha256
from pathlib import Path
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/tabpfn_v1_local_d04"
REPORT = ROOT / "reports/tabpfn_v1_local_d04"
REV = "bef0cf257f3c4c519a2f8e301e0b81a26ae73aff"
REPO = "https://github.com/PriorLabs/TabPFN"
WEIGHT_NAME = "tabpfn/models_diff/prior_diff_real_checkpoint_n_0_epoch_42.cpkt"
WEIGHT = OUT / WEIGHT_NAME
TREE = "https://api.github.com/repos/PriorLabs/TabPFN/git/trees/"+REV+"?recursive=1"


def ensure_release():
    report_path = REPORT / "release.json"
    if WEIGHT.exists() and report_path.exists():
        metadata = json.loads(report_path.read_text())
        assert sha256(WEIGHT.read_bytes()).hexdigest() == metadata["checkpoint_sha256"]
        return
    with urlopen(TREE, timeout=40) as response:
        tree = json.load(response)
    assert tree["sha"] == REV and not tree["truncated"]
    chosen = {v["path"]:v for v in tree["tree"] if v["path"] in (WEIGHT_NAME, "README.md", "pyproject.toml")
              or (v["path"].startswith("tabpfn/") and v["path"].endswith(".py"))}
    def fetch(item):
        name, meta = item
        path = OUT / name
        header = f"blob {meta['size']}\0".encode()
        def identify(file):
            git, content = sha1(header), sha256()
            with file.open("rb") as stream:
                while chunk := stream.read(1<<20):
                    git.update(chunk)
                    content.update(chunk)
            return git.hexdigest(), content.hexdigest()
        if path.exists() and path.stat().st_size == meta["size"]:
            git, digest = identify(path)
            if git == meta["sha"]:
                return name, digest
        url = "https://raw.githubusercontent.com/PriorLabs/TabPFN/"+REV+"/"+name
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as sink:
            if name == WEIGHT_NAME:
                for offset in range(0, meta["size"], 4<<20):
                    end = min(offset+(4<<20), meta["size"]) - 1
                    request = Request(url+f"?offset={offset}", headers={"Range":f"bytes={offset}-{end}"})
                    with urlopen(request,timeout=60) as stream:
                        assert stream.headers["Content-Range"] == f"bytes {offset}-{end}/{meta['size']}"
                        data = stream.read()
                    assert len(data) == end-offset+1
                    sink.write(data)
            else:
                with urlopen(url, timeout=60) as stream:
                    sink.write(stream.read())
        git, digest = identify(tmp)
        assert git == meta["sha"] and tmp.stat().st_size == meta["size"], name
        tmp.replace(path)
        return name, digest
    with ThreadPoolExecutor(5) as pool:
        hashes = dict(pool.map(fetch,chosen.items()))
    assert hashes.keys() == chosen.keys() and WEIGHT.stat().st_size == 103350223
    REPORT.mkdir(exist_ok=True)
    report = dict(repository=REPO, revision=REV, tree= TREE, original_branch="tabpfn_v1",
                  paper="https://arxiv.org/abs/2207.01848", README=REPO+"/blob/"+REV+"/README.md",
                  checkpoint=WEIGHT_NAME, checkpoint_sha256=hashes[WEIGHT_NAME], files=hashes)
    report_path.write_text(json.dumps(report,indent=2)+"\n")
    print(len(hashes), hashes[WEIGHT_NAME])


if __name__ == "__main__":
    ensure_release()
