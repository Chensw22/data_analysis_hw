"""Built with PriorLabs-TabPFN. Native single- versus paired-feature checkpoints."""

import os

for env in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[env] = "1"
os.environ.update(
    HF_HUB_OFFLINE="1",
    HF_HUB_DISABLE_TELEMETRY="1",
    TABPFN_NO_BROWSER="1",
    TABPFN_MODEL_VERSION="v2",
    PYTORCH_ENABLE_MPS_FALLBACK="1",
)

from dataclasses import asdict, is_dataclass
import hashlib
import importlib.metadata
import json
from pathlib import Path
import resource
import sys
from time import perf_counter

import numpy as np
import torch
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.tababax_probe_d03.run import read_rows
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/tabpfn_small_architecture_d06"
REPORT = ROOT / "reports/tabpfn_small_architecture_d06"
SOURCE = ROOT / "reports/pretrained_architecture_sources.json"
ORD = ROOT / "artifacts/tabpfn_v2_matched_regions_d04"
NAMES = ("default", "gn2p4bpt")
CATS = ("HomePlanet", "Destination", "Deck", "Side", "CryoSleep", "VIP")
SPEC = {s["key"]: s for s in json.loads(SOURCE.read_text())["members"]}


def canonical(x):
    if is_dataclass(x):
        return asdict(x)
    if hasattr(x, "model_dump"):
        return x.model_dump()
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"Unsupported configuration field: {type(x)}")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, default=canonical, sort_keys=True).encode()).hexdigest()


def verify():
    source = json.loads(SOURCE.read_text())
    assert sha256(ROOT / "third_party/tabpfn-v2-LICENSE.txt") == source["license_sha256"]
    assert sorted(k for k in SPEC if SPEC[k]["features_per_group"] == 1)[0] == NAMES[1]
    for spec in SPEC.values():
        path = ROOT / "artifacts/pretrained" / spec["filename"]
        assert path.stat().st_size == spec["bytes"] and sha256(path) == spec["sha256"]


def model(name, x, device, inference=None):
    args = {}
    if inference is not None:
        args["inference_config"] = asdict(inference)
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V2,
        model_path=ROOT / "artifacts/pretrained" / SPEC[name]["filename"],
        n_estimators=4,
        device=device,
        random_state=441,
        n_preprocessing_jobs=1,
        categorical_features_indices=[x.columns.get_loc(c) for c in CATS],
        **args,
    )


def predict(name, x, y, s, q, device, config):
    start = perf_counter()
    clf = model(name, x, device, config)
    clf.fit(x.iloc[s], y[s])
    np.testing.assert_array_equal(clf.classes_, [0, 1])
    actual = {k: getattr(clf.configs_[0], k) for k in ("features_per_group", "emsize", "nhead", "nlayers")}
    assert all(actual[k] == SPEC[name][k] for k in actual)
    expected = digest(config)
    assert digest(clf.get_inference_config()) == expected
    ensemble = digest(clf.ensemble_configs_)
    blocks = []
    driver = []
    for i in range(0, len(q), 256):
        blocks.append(clf.predict_proba(x.iloc[q[i : i + 256]])[:, 1])
        if device == "mps":
            driver.append(torch.mps.driver_allocated_memory())
    p = np.concatenate(blocks)
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()
    resource_stats = dict(
        architecture=actual, inference=expected, views=ensemble, seconds=perf_counter() - start
    )
    if driver:
        resource_stats["max_observed_mps_driver_bytes"] = max(driver)
    return p, resource_stats


def archive(tag, ids, y, s, q):
    path = ORD / f"{tag}_ordinary.npz"
    with np.load(path) as z:
        for k, v in (
            ("q", q),
            ("ids", ids[q]),
            ("support", ids[s]),
            ("labels", y[s]),
            ("members", 4),
            ("checkpoint", SPEC["default"]["sha256"]),
            ("device", "mps"),
        ):
            np.testing.assert_array_equal(z[k], v)
        return z["p"]


def go(tag, device):
    verify()
    x, y, ids, s, q = read_rows(4 if tag == "probe" else int(tag[-1]) if tag.startswith("fold") else "full")
    if tag == "probe":
        selected = np.random.default_rng(61730)
        s = np.sort(selected.choice(s, 256, replace=False))
        q = np.sort(selected.choice(q, 32, replace=False))
    reference = None if tag in ("full", "probe") else archive(tag, ids, y, s, q)
    config = model("default", x, device).get_inference_config()
    if device == "cpu":
        config.MAX_CPU_SAMPLES = 2048
    outputs, info = [], {}
    start = perf_counter()
    for name in NAMES:
        if device == "mps" and name == "default" and reference is not None:
            # Reproduce one complete archived query batch to preserve any batchwise preprocessing.
            val, stats = predict(name, x, y, s, q[:256], device, config)
            diff = np.max(abs(reference[: len(val)] - val))
            np.testing.assert_allclose(reference[: len(val)], val, rtol=0, atol=5e-5)
            np.testing.assert_array_equal(reference[: len(val)] >= 0.5, val >= 0.5)
            pred = reference
            stats["archive_checked_rows"] = len(val)
            stats["archive_max_difference"] = float(diff)
        else:
            pred, stats = predict(name, x, y, s, q, device, config)
        info[name] = stats
        outputs.append(pred)
        if device == "mps":
            torch.mps.empty_cache()
    assert info[NAMES[0]]["views"] == info[NAMES[1]]["views"]
    if reference is not None and device == "cpu":
        info["archived_default_mps"] = dict(
            max_abs_difference=float(np.max(abs(reference - outputs[0]))),
            decision_flips=int(np.sum((reference >= 0.5) != (outputs[0] >= 0.5))),
        )
    dest = OUT / (tag + ".npz")
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        s=s,
        q=q,
        support_ids=ids[s],
        ids=ids[q],
        labels=y[s],
        p=outputs,
        checkpoints=[SPEC[n]["sha256"] for n in NAMES],
        protocol=sha256(REPORT / "protocol.json"),
        device=device,
        views=info[NAMES[0]]["views"],
        src=sha256(SOURCE),
    )
    tmp.replace(dest)
    info.update(
        rows=len(s),
        query=len(q),
        device=device,
        sha256=sha256(dest),
        seconds=perf_counter() - start,
        peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
        versions={k: importlib.metadata.version(k) for k in ("tabpfn", "torch", "pandas", "scikit-learn")},
    )
    (REPORT / (tag + ".json")).write_text(json.dumps(info, indent=2) + "\n")
    print(tag, info, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if sys.argv[2] == "mps":
        torch.mps.set_per_process_memory_fraction(0.5)
    with threadpool_limits(1):
        go(sys.argv[1], sys.argv[2])
