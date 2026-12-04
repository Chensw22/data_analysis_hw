"""Reconstruct last ICL-layer support weights and pair them with held-booking residuals."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import sys
from unittest.mock import patch

for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import torch
from tabicl._model import attention
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.regional_overlap_d04.run import shuffled_by_booking
from experiments.tababax_probe_d03.run import read_rows
from experiments.tabicl_row_representation_d03.run import estimator

ART = ROOT / "artifacts"
STUDY = "tabicl_attention_bias_d04"
OUT = ART / STUDY
GEOMETRY = ART / "tabicl_row_representation_d03"
WEIGHT_SHA = "bdc7dbd5e4ff21f8f0456fcf90c6b7cdf72dbea960f2d05b19bec19f9b3d4ed0"


def capture(model, frame, support_values):
    """Observe final, projected Q/K/V without changing the actual forward result."""
    native = attention.sdpa_with_flattened_batch
    active = False
    count, ask = len(support_values), len(frame)
    values = torch.tensor(support_values, dtype=torch.float32)
    queries, keys, outputs, errors, norm_errors, panel_sums = [], [], [], [], [], []

    def enter(module, args, kwargs):
        nonlocal active
        assert not active and kwargs["train_size"] == count and kwargs.get("cached_kv") is None
        active = True

    def leave(module, args, output):
        nonlocal active
        assert active
        active = False

    def observe(q, k, v, attn_mask=None, dropout_p=0., ssmax_layer=None):
        result = native(q, k, v, attn_mask, dropout_p, ssmax_layer)
        if not active:
            return result
        assert attn_mask is None and dropout_p == 0. and len(q) == 1 and q.ndim == 4
        assert q.shape[-2] == count + ask and k.shape == v.shape and k.shape[-2] == count
        scaled = q if ssmax_layer is None else ssmax_layer(q, count)
        held = scaled[0, :, count:].contiguous()
        key, val, authoritative = k[0], v[0], result[0, :, count:]
        head_stats = []
        error, unit_error = 0., 0.
        for start in range(0, ask, 32):
            end = min(ask, start + 32)
            scores = held[:, start:end] @ key.transpose(-1, -2) / math.sqrt(key.shape[-1])
            weights = scores.softmax(dim=-1)
            rebuilt = weights @ val
            error = max(error, float((rebuilt-authoritative[:, start:end]).abs().max()))
            unit_error = max(unit_error, float((weights.sum(-1)-1.).abs().max()))
            n_eff = weights.square().sum(-1).reciprocal()
            head_stats.append(torch.cat((weights @ values, n_eff[..., None]), dim=-1))
        assert error < 1.5e-4 and unit_error < 2e-6, (error, unit_error)
        queries.append(held.detach().numpy().copy())
        keys.append(key.detach().numpy().copy())
        outputs.append(authoritative[:, :1].detach().numpy().copy())
        errors.append(error)
        norm_errors.append(unit_error)
        panel_sums.append(torch.cat(head_stats, dim=1).detach().numpy())
        return result

    block = model.model_.icl_predictor.tf_icl.blocks[-1]
    before = block.register_forward_pre_hook(enter, with_kwargs=True)
    after = block.register_forward_hook(leave)
    try:
        with patch.object(attention, "sdpa_with_flattened_batch", observe):
            p = model.predict_proba(frame)[:, 1]
    finally:
        before.remove()
        after.remove()
    assert len(queries) == model.n_estimators and not active
    return dict(query_projection=np.stack(queries), key_projection=np.stack(keys), head_stats=np.stack(panel_sums),
                first_native_head_values=np.stack(outputs), reconstruction_error=np.array(errors),
                normalization_error=np.array(norm_errors), native_p=p)


def run(k, panel, smoke=False):
    x, y, ids, anchor, query = read_rows(k)
    tag = "full" if k == "full" else f"fold{k}"
    with np.load(GEOMETRY / f"{tag}_geometry.npz") as geo:
        np.testing.assert_array_equal(geo["anchor"], anchor)
        np.testing.assert_array_equal(geo["query"], query)
        train = geo["train"]
        support = anchor if panel == "ordinary" else geo["support"][int(panel)]
        ask = query if panel == "ordinary" else query[geo["assign"] == int(panel)]
    base_file = (ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz" if panel == "ordinary" else
                 GEOMETRY / f"{tag}_cluster{panel}.npz")
    with np.load(base_file) as saved:
        np.testing.assert_array_equal(saved["query"], ask)
        if panel != "ordinary":
            np.testing.assert_array_equal(saved["support"], support)
        previous = saved["p"]
    if smoke:
        ask = ask[:6]
        previous = previous[:len(ask)]
    groups = np.char.partition(ids.astype(str), "_")[:, 0]
    assert len(np.unique(support)) == 2048 and np.isin(support, train).all()
    assert not np.intersect1d(groups[train], groups[ask]).size
    teacher_file = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    with np.load(teacher_file) as teacher:
        np.testing.assert_array_equal(teacher["train"], ids[train])
        np.testing.assert_array_equal(teacher["support"], ids[train])
        expected, inner = teacher["scores"], teacher["inner"]
        np.testing.assert_array_equal(np.unique(inner), [0, 1, 2])
        for split in range(3):
            assert not np.intersect1d(groups[train[inner == split]], groups[train[inner != split]]).size
    shuffled, _ = shuffled_by_booking(y[train] - expected, groups[train], ids[train])
    slots = np.searchsorted(train, support)
    np.testing.assert_array_equal(train[slots], support)
    support_values = np.column_stack((y[support], expected[slots], shuffled[slots]))
    weight_path = ART / "pretrained/tabicl-classifier-v2-20260212.ckpt"
    with weight_path.open("rb") as source:
        assert hashlib.file_digest(source, "sha256").hexdigest() == WEIGHT_SHA
    model = estimator(4, False)
    model.fit(x.iloc[support], y[support])
    state = capture(model, x.iloc[ask], support_values)
    replay_error = float(np.abs(previous - state["native_p"]).max())
    assert replay_error < 3e-4, replay_error
    print(tag, panel, state["head_stats"].shape, "max native error", replay_error,
          "max attention output error", state["reconstruction_error"].max(), flush=True)
    if not smoke:
        destination = OUT / f"{tag}_{panel}.npz"
        temp = destination.with_suffix(".tmp.npz")
        # Q and K retain every individual view/head weighting. A full dense weights tensor is redundant.
        np.savez_compressed(temp, query=ask, support=support, query_ids=ids[ask], support_ids=ids[support],
                            support_values=support_values, model_sha256=WEIGHT_SHA, replay_error=replay_error, **state)
        temp.replace(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fold")
    parser.add_argument("panel")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with threadpool_limits(1):
        run(args.fold if args.fold == "full" else int(args.fold), args.panel, args.smoke)
