"""Fetch the authors' pinned inference package and v3 weights, verifying all bytes."""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import requests

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/tabcausal_blanket_d06"
REPORT = ROOT / "reports" / ART.name
REPO = "LAMDA-Tabular/TabCausal"
CODE = "70d009c7fc107450696ea7199ab04d04358febec"
WEIGHTS = "3ee642730c5255a3b552d618e370b3d933a3ce84"
DIGEST = "98a20df0bcc2bfe693346592bb0e7a68f4971ac42ef85b5f96593b12669bfa0c"
MODEL = ART / "tabcausal-v3.pt"


def get(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


def install(entry):
    name = entry["path"]
    path = ART / "source" / name
    content = path.read_bytes() if path.exists() else get(f"https://raw.githubusercontent.com/{REPO}/{CODE}/{name}")
    header = f"blob {len(content)}\0".encode()
    assert hashlib.sha1(header + content).hexdigest() == entry["sha"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        path.write_bytes(content)
    return name, hashlib.sha256(content).hexdigest()


def main():
    index = json.loads(get(f"https://api.github.com/repos/{REPO}/git/trees/{CODE}?recursive=1"))
    files = [v for v in index["tree"] if v["path"].startswith("tabcausal/") and v["path"].endswith(".py")]
    with ThreadPoolExecutor(max_workers=4) as pool:
        source = dict(pool.map(install, files))
    url = f"https://huggingface.co/{REPO}/resolve/{WEIGHTS}/checkpoints/tabcausal-v3.pt"
    content = MODEL.read_bytes() if MODEL.exists() else get(url)
    assert len(content) == 23744193 and hashlib.sha256(content).hexdigest() == DIGEST
    if not MODEL.exists():
        temp = MODEL.with_suffix(".part")
        temp.write_bytes(content)
        temp.replace(MODEL)
    info = dict(code=f"https://github.com/{REPO}/tree/{CODE}", code_files=source, weight=url,
                sha256=DIGEST, bytes=len(content), publication="https://arxiv.org/abs/2605.31156")
    (REPORT / "source.json").write_text(json.dumps(info, indent=2) + "\n")
    print(len(source), len(content), flush=True)


if __name__ == "__main__":
    main()
