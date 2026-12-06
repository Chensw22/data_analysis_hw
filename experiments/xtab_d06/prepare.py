"""Retrieve and verify the author's two released backbones and original model code."""
import ast
import hashlib
import json
from pathlib import Path
from urllib.parse import quote
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/xtab_d06"
REPORT = ROOT / "reports/xtab_d06"
MODEL_PATH = "autogluon-submission/multimodal/src/autogluon/multimodal/models/"


def prepare():
    source = json.loads((REPORT / "source.json").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for name, (remote, digest) in source["files"].items():
        local = OUT / name
        if not local.exists():
            url = f"https://raw.githubusercontent.com/BingzhaoZhu/XTab/{source['revision']}/{quote(remote)}"
            with urlopen(url, timeout=75) as stream:
                payload = stream.read()
            assert hashlib.sha256(payload).hexdigest() == digest
            local.write_bytes(payload)
        assert hashlib.sha256(local.read_bytes()).hexdigest() == digest, local

    package = OUT / "author_xtab"
    package.mkdir(exist_ok=True)
    with ZipFile(OUT / "autogluon-submission.zip") as bundle:
        (package / "ft_transformer.py").write_bytes(bundle.read(MODEL_PATH + "ft_transformer.py"))
        full = bundle.read(MODEL_PATH + "utils.py").decode()
        init = next(node for node in ast.parse(full).body if getattr(node, "name", "") == "init_weights")
        (package / "utils.py").write_text("from torch import nn\n\n" + ast.get_source_segment(full, init) + "\n")
        for name in ("LICENSE", "NOTICE"):
            (package / name).write_bytes(bundle.read("autogluon-submission/" + name))
    (package / "__init__.py").touch()


if __name__ == "__main__":
    prepare()
