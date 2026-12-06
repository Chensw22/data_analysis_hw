"""Pin SAP's source, model weights and text encoder for use without network access."""

from hashlib import file_digest
import json
from pathlib import Path
import subprocess
import sys

from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/flextab_d06"
SOURCE = json.loads((ROOT / "reports/flextab_d06/source.json").read_text())


def main():
    OUT.mkdir(exist_ok=True)
    code = OUT / "source"
    if not code.exists():
        subprocess.run(["git", "clone", "--quiet", SOURCE["code"]["repo"], code], check=True)
    subprocess.run(["git", "checkout", "--detach", SOURCE["code"]["revision"]], cwd=code, check=True)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", "flextab"], cwd=code, check=True)
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--target", OUT / "runtime",
         "--link-mode", "hardlink", "--no-deps", *SOURCE["runtime"]], check=True
    )
    for repo, spec in SOURCE["weights"].items():
        target = OUT / "hub" / ("models--" + repo.replace("/", "--"))
        ref = spec["revision"]
        snap = target / "snapshots" / ref
        snap.mkdir(parents=True, exist_ok=True)
        for name, digest in spec["files"].items():
            path = Path(hf_hub_download(repo, name, revision=ref))
            with path.open("rb") as stream:
                assert file_digest(stream, "sha256").hexdigest() == digest, name
            dest = snap / name
            if not dest.is_symlink():
                dest.symlink_to(path.resolve())
            assert dest.resolve() == path.resolve()
        (target / "refs").mkdir(exist_ok=True)
        (target / "refs/main").write_text(ref)


if __name__ == "__main__":
    main()
