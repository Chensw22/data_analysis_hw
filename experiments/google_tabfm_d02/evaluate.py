"""Evaluate Google's pinned, native BF16 TabFM 1.1 classifier on whole held-out orders."""
import argparse
import hashlib
import json
from pathlib import Path
import resource
import sys
import time
import threading

import numpy as np
from scipy.special import logit
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "artifacts/tabfm_1_1_d02"
sys.path[:0] = [str(WEIGHTS / "packages"), str(ROOT / "experiments/lightpfn_d02")]
from run import DESIGN, load_manifest
from tabfm import TabFMClassifier
from tabfm.src.pytorch.model import TabFM

SHA256 = "c34b2acf1274b2e7e2ccaf60b191e625a35da5416f1548dcd5b732f2aad1e717"
CONFIG = dict(col_nhead=4, col_num_blocks=3, col_num_inds=256, decoder_hidden=2048, embed_dim=128,
              feature_group_size=3, ff_factor=4, icl_nhead=8, icl_num_blocks=24, is_classifier=True,
              max_classes=10, num_freq=32, row_nhead=8, row_num_blocks=3, row_num_cls=8)


def group_sample(pool, group, size, seed):
    orders, counts = np.unique(group[pool], return_counts=True)
    selected, left = [], size
    for k in np.random.default_rng(seed).permutation(len(orders)):
        if counts[k] <= left:
            selected.append(orders[k])
            left -= counts[k]
        if left == 0:
            break
    assert left == 0
    return pool[np.isin(group[pool], selected)]


def load_model():
    weight = WEIGHTS / "model.safetensors"
    assert weight.stat().st_size == 820550772
    with weight.open("rb") as stream:
        assert hashlib.file_digest(stream, "sha256").hexdigest() == SHA256
    with torch.device("meta"):
        model = TabFM(**CONFIG)
    original = load_file(str(weight), device="cpu")
    assert len(original) == 913 and {p.dtype for p in original.values()} == {torch.bfloat16}
    model.load_state_dict(original, assign=True, strict=True)
    assert sum(t.numel() for t in original.values()) == 410220666
    assert all(t.data_ptr() == original[k].data_ptr() for k, t in model.state_dict().items())
    return model.eval()


def run(contexts, query_limit, members, device):
    torch.set_num_threads(2)
    x, y, group, ids = load_manifest()
    # PyPI TabFM's categorical encoder accepts ordinary object and numeric columns.
    for col in x.select_dtypes(include=["string", "category", "object"]):
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(z["y"], y)
        np.testing.assert_array_equal(z["group"], group)
        eligible = np.flatnonzero(~z["reserved"][:len(y)])
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        old, held = z["parent"], np.flatnonzero(z["later"])
    if query_limit:
        held = group_sample(held, group, query_limit, 103)
    assert not np.isin(group[eligible], group[held]).any()
    with np.load(ROOT / "artifacts/causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        baseline = z["causilo_full"][held]
    best = logit(baseline.clip(1e-7, 1 - 1e-7)) + np.where(old[held], np.log(2), -np.log(2)) >= 0
    model = load_model().to(device)
    out = ROOT / "reports/google_tabfm_1_1_d02"
    out.mkdir(exist_ok=True)
    for size in contexts:
        train = group_sample(eligible, group, size, 402)
        start = time.monotonic()
        clf = TabFMClassifier(model=model, n_estimators=members, random_state=441, batch_size=1)
        peak_gpu = [0]
        finished = threading.Event()

        def sample_gpu():
            while not finished.wait(.15):
                peak_gpu[0] = max(peak_gpu[0], torch.mps.driver_allocated_memory())

        probe = threading.Thread(target=sample_gpu, daemon=True) if device == "mps" else None
        if probe:
            probe.start()
        try:
            clf.fit(x.iloc[train], y[train])
            prob = clf.predict_proba(x.iloc[held])[:, 1]
        finally:
            finished.set()
            if probe:
                probe.join()
        assert np.isfinite(prob).all() and np.ptp(prob) > 0.1
        right = (prob >= .5) == y[held]
        against = {key: dict(correct=int((pred == y[held]).sum()),
                             fixed=int(((pred != y[held]) & right).sum()), harmed=int(((pred == y[held]) & ~right).sum()))
                   for key, pred in (("causilo_default", baseline >= .5), ("public_59254610", best))}
        report = dict(version="google/tabfm-1.1.0-pytorch@d7cfd3b8d184d7c8fed4210aeba9e1c967d45f2a",
                      code="tabfm==1.0.1, released TabFM generic class; strict native BF16 assignment",
                      device=device, weight_sha256=SHA256, context=len(train), query=len(held), members=members, correct=int(right.sum()),
                      log_loss=float(-np.log(np.where(y[held], prob, 1 - prob).clip(1e-12)).mean()), comparisons=against,
                      runtime_seconds=time.monotonic()-start, sampled_mps_driver_peak_bytes=peak_gpu[0], peak_rss_bytes_macos=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        stem=f"{device}_members{members}_context{size}_query{len(held)}"
        (out / f"{stem}.json").write_text(json.dumps(report, indent=2) + "\n")
        np.savez_compressed(WEIGHTS / f"{stem}.npz", ids=ids[held], context_ids=ids[train], prediction=prob)
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--contexts", type=int, nargs="+", default=[128])
    parser.add_argument("--query", type=int, default=64)
    parser.add_argument("--members", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    args = parser.parse_args()
    run(args.contexts, args.query, args.members, args.device)
