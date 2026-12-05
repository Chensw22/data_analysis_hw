"""Score the pinned NVIDIA Kumo model on matched regional supports."""

import sys
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import kumo_resource_probe as backend
from exaone_validation_data import compact_features

ART = ROOT / "artifacts"
OUT = ART / "kumo_booking_regions_d05"
SOURCE = ART / "tabicl_label_sensitive_distance_d04"


def ensure_checkpoint():
    if not backend.CHECKPOINT.exists():
        url = f"https://huggingface.co/nvidia/Kumo-Tabular/resolve/{backend.MODEL_REVISION}/medium/classifier.pt"
        with NamedTemporaryFile(dir=backend.CHECKPOINT.parent, delete=False) as tmp:
            path = Path(tmp.name)
            try:
                with urlopen(url, timeout=90) as response:
                    copyfileobj(response, tmp)
                tmp.flush()
                if path.stat().st_size != 246117940 or backend.sha(path) != backend.WEIGHT_SHA:
                    raise ValueError("Downloaded Kumo weights failed the pinned digest check")
                path.replace(backend.CHECKPOINT)
            finally:
                path.unlink(missing_ok=True)
    backend.verify_checkpoint()


def main(tag):
    torch.set_num_threads(2)
    torch.mps.set_per_process_memory_fraction(0.60)
    ensure_checkpoint()
    state = torch.load(backend.CHECKPOINT, map_location="cpu", weights_only=True)
    model = backend.new_model(state, "mps")
    del state
    raw = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{split}.csv") for split in ("train", "test")], ignore_index=True
    )
    ids = raw.PassengerId.to_numpy(str)
    n = int(raw.Transported.notna().sum())
    y = raw.Transported.iloc[:n].astype(int).to_numpy()
    groups = raw.PassengerId.str[:4].to_numpy(str)
    x = compact_features(raw)
    file = SOURCE / f"{tag}_geometry.npz"
    with np.load(file) as g:
        t, q, anchor, plans, routes = g["train"], g["q"], g["anchor"], g["supports"], g["assignments"]
    assert not set(groups[t]).intersection(groups[q])
    OUT.mkdir(exist_ok=True)
    for name, s, rows in [
        ("ordinary", anchor, q),
        *[
            (f"{arm}_{c}", s, q[routes[arm] == c])
            for arm, plan in enumerate(plans)
            for c, s in enumerate(plan)
        ],
    ]:
        assert len(np.unique(s)) == 2048 and np.isin(s, t).all()
        path = OUT / f"{tag}_{name}.npz"
        if path.exists():
            continue
        fit_x = backend.features(x.iloc[s])
        fit_y = backend.labels(y[s])
        probs = np.empty(len(rows))
        for start in range(0, len(rows), 256):
            ask = rows[start : start + 256]
            p, _ = backend.probabilities(
                model, fit_x, fit_y, backend.features(x.iloc[ask]), "mps", estimators=2, seed=441
            )
            probs[start : start + len(ask)] = p
        torch.mps.synchronize()
        peak = backend.snapshot("mps")
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            train=ids[s],
            labels=y[s],
            ids=ids[rows],
            q=rows,
            p=probs,
            weights=backend.WEIGHT_SHA,
            plan=backend.sha(file),
            mps_bytes=peak["mps_driver_bytes"],
        )
        tmp.replace(path)
        backend.cleanup("mps")


if __name__ == "__main__":
    if sys.argv[1:] == ["--restore"]:
        ensure_checkpoint()
    else:
        main(sys.argv[1])
