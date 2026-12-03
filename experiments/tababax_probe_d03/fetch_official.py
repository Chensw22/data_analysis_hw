"""Fetch the pinned TabAbax source and classification checkpoint and verify the publisher digest."""
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/tababax_probe_d03"
REPORT = ROOT / "reports/tababax_probe_d03"
SOURCE = "1de24dd94ab40dc7671543c5c1575f7c8b908be0"
WEIGHTS = "6ce3f6350d67f5f3584df2e612666373c27e29f5"
REPO = "tababax-ai/TabAbax"


def fetch(url, path, expected=None, size=None):
    if not path.exists():
        temp = path.with_suffix(path.suffix+".part")
        with urlopen(Request(url,headers={"User-Agent":"spaceship-titanic-research"}),timeout=60) as response, temp.open("wb") as fp:
            while chunk := response.read(1024*1024):
                fp.write(chunk)
        material = temp
    else:
        material = path
    with material.open("rb") as fp:
        digest = hashlib.file_digest(fp,"sha256").hexdigest()
    if expected is not None and digest!=expected:
        raise ValueError("Checkpoint SHA-256 differs from the publisher digest")
    if size is not None and material.stat().st_size!=size:
        raise ValueError("Incorrect file length")
    if material!=path:
        material.replace(path)
    return dict(url=url,bytes=path.stat().st_size,sha256=digest)


def main():
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    metadata=f"https://huggingface.co/api/models/{REPO}/revision/{WEIGHTS}?blobs=true"
    with urlopen(metadata,timeout=40) as resp:
        release=json.load(resp)
    assert release["sha"]==WEIGHTS
    entry,= [f for f in release["siblings"] if f["rfilename"]=="tababax-classifier.ckpt"]
    weights=fetch(f"https://huggingface.co/{REPO}/resolve/{WEIGHTS}/tababax-classifier.ckpt",
                  OUT/"classifier.ckpt",entry["lfs"]["sha256"],entry["size"])
    code=fetch(f"https://codeload.github.com/tababax-research/TabAbax/tar.gz/{SOURCE}",OUT/"author_code.tar.gz")
    report=dict(source_revision=SOURCE,weights_revision=WEIGHTS,source=code,classification=weights,
                model_card=f"https://huggingface.co/{REPO}/tree/{WEIGHTS}",metadata=metadata)
    (REPORT/"release.json").write_text(json.dumps(report,indent=2)+"\n")
    print(report,flush=True)


if __name__=="__main__":
    main()
