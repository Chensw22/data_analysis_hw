"""Fetch the official inference implementation and stage-C classification checkpoint."""
import hashlib
import json
from pathlib import Path
import tarfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/ftfm_d04"
REPORT = ROOT / "reports/ftfm_d04"
SOURCE_REV = "7e5e237daa26ef20f0faec1650d000b04de5122e"
WEIGHTS_REV = "a8362b12392a80d2e4618e91e6ce02b0bed2781d"
WEIGHT_SHA = "03fba2265ca43727bccdee0d661766e9229991bbf29c48ac45ff8a6f61f0b39d"
CODE_SHA = "cc4edf7478d1c6f9abe284085f678f274e1fd9d43edbab67f0b7672c0038656b"
SOURCE = OUT / ("ftfm-official-" + SOURCE_REV)
WEIGHTS = OUT / "weights"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fetch(url, path, expected=None):
    if not path.is_file():
        temp = path.with_suffix(path.suffix + ".part")
        with urlopen(url, timeout=150) as response, temp.open("wb") as sink:
            while block := response.read(1024 * 1024):
                sink.write(block)
        if expected and digest(temp) != expected:
            raise ValueError(f"Checksum mismatch for {path.name}")
        temp.replace(path)
    actual = digest(path)
    assert expected is None or actual == expected
    return dict(url=url, sha256=actual, bytes=path.stat().st_size)


def main():
    WEIGHTS.mkdir(exist_ok=True, parents=True)
    REPORT.mkdir(exist_ok=True, parents=True)
    source_url = "https://codeload.github.com/machinelearningnuremberg/ftfm-official/tar.gz/" + SOURCE_REV
    base = "https://huggingface.co/josifgrabocka/ftfm/resolve/" + WEIGHTS_REV + "/"
    files = {"source": fetch(source_url, OUT/"source.tar.gz", CODE_SHA)}
    if not SOURCE.exists():
        with tarfile.open(OUT/"source.tar.gz") as archive:
            archive.extractall(OUT, filter="data")
    files["checksums"] = fetch(base+"checksums.sha256", WEIGHTS/"checksums.sha256")
    checksums = {row.split()[1]: row.split()[0] for row in (WEIGHTS/"checksums.sha256").read_text().splitlines()}
    assert checksums["model.safetensors"] == WEIGHT_SHA
    # The release refreshed its model card after producing the checkpoint checksums.
    # This is the README at exactly WEIGHTS_REV, verified against its Git blob.
    checksums["README.md"] = "be7c691bc07bb7b5b7e8dd9d09d3bd144b91642c8db3867802d8b81fcd0fd502"
    for name in ("model.safetensors", "config.json", "README.md", "LICENSE-WEIGHTS.md"):
        files[name] = fetch(base+name, WEIGHTS/name, checksums.get(name))
    assert files["model.safetensors"]["bytes"] == 486610576
    manifest = dict(source_revision=SOURCE_REV, weights_revision=WEIGHTS_REV, files=files,
                    authors="Josif Grabocka, University of Technology Nuremberg",
                    paper="https://arxiv.org/abs/2610.25558",
                    model_card="https://huggingface.co/josifgrabocka/ftfm/tree/"+WEIGHTS_REV,
                    code_license="Apache-2.0", weights_license="CC-BY-NC-4.0")
    (REPORT/"release.json").write_text(json.dumps(manifest, indent=2)+"\n")


if __name__ == "__main__":
    main()
