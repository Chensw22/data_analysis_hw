"""Restore the authors' pinned recurrent checkpoint, inference implementation, and matching runtime."""

import hashlib
from pathlib import Path
import subprocess
import tempfile
import time

import requests

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / "artifacts/pretrained/tabloop-u234"
REPO = "Tabloop/looped-tabiclv2-u234-stage2-stage3"
REV = "4c0ddcde95ee841094804fc5e127262595d0f53f"
FILES = {
    "stage3-10k.ckpt": "e9fab30ccbe042bb2984b548a6c01b9c3aff48b592f758e65ce57a95d1f2c328",
    "looped_patch.py": "84bf2755dadb95e79bedc41704d8b51b4ca776416f61f934f1a7953feb3770b0",
    "inference.py": "2c14612b6e168ae7afe467cb9daafd8103c615780d3629adb9f31795b48cfd46",
    "looped_config.json": "57ecca9acddf2f1cce3a78340dc289cb200e40aa457239a567dc6d5aa510b613",
    "README.md": "5245d75f7c77d2fda69d21dccd927f90f729a5da09435f1b29cdca05ea5ff012",
}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def restore():
    MODEL.mkdir(exist_ok=True)
    for name, expected in FILES.items():
        path = MODEL / name
        if path.is_file() and digest(path) == expected:
            continue
        for attempt in range(4):
            with tempfile.NamedTemporaryFile(dir=MODEL, delete=False) as tmp:
                partial = Path(tmp.name)
                try:
                    with requests.get(
                        f"https://huggingface.co/{REPO}/resolve/{REV}/{name}", stream=True, timeout=(12, 40)
                    ) as resp:
                        resp.raise_for_status()
                        for part in resp.iter_content(1024 * 1024):
                            tmp.write(part)
                    tmp.flush()
                    if digest(partial) != expected:
                        raise ValueError("Upstream content differs: " + name)
                    partial.replace(path)
                    break
                except requests.RequestException:
                    if attempt == 3:
                        raise
                    time.sleep(2**attempt)
                finally:
                    partial.unlink(missing_ok=True)
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            str(ROOT / ".venv-tabpfn/bin/python"),
            "--no-deps",
            "--target",
            str(ROOT / "artifacts/tabloop_runtime_d05"),
            "tabicl==2.1.1",
        ],
        check=True,
    )


if __name__ == "__main__":
    restore()
