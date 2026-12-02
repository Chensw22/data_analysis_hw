"""Adapt how strongly the final Causilo attention heads select demonstrations."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/lightpfn_d02"))
sys.path.insert(0, str(ROOT))
from run import DESIGN, load_manifest, model_factory
from scored_causilo_incumbent import load

STEP = .125


def last_layer(model):
    block = model._engine.model.prediction
    permutation, = model._engine.state.dataset.ensemble.class_permutations
    return block.layers[-1], block.head, permutation[:2]


def sensitivities(model, queries):
    """Change each head's retrieval temperature, reusing all earlier network layers."""
    layer, head, (negative, positive) = last_layer(model)
    attention = layer.attention
    attend, finish = attention.attend, layer._finish
    captured = {}
    gradients, logits = [], []

    def save_query(module, args, output):
        captured["query"] = output

    def save_heads(module, args):
        captured["heads"] = args[0]

    def attend_with_perturbation(query, context, weights=None, **kwargs):
        update = attend(query, context, weights, **kwargs)
        scaled = captured.pop("query")
        bias = weights.key_bias(query).reshape(-1, 1, 1, context.key.shape[-2]) if weights is not None else None
        keys = context.key.reshape(scaled.shape[0], *context.key.shape[-3:])
        values = context.value.reshape(scaled.shape[0], *context.value.shape[-3:])
        changed = F.scaled_dot_product_attention(scaled * np.exp(STEP), keys, values, attn_mask=bias)
        base = captured.pop("heads")
        captured["delta"] = changed.transpose(-2, -3).reshape_as(base) - base
        return update

    def finish_with_sensitivities(rows, update):
        encoded = finish(rows, update)
        raw = head(encoded)
        base = raw[..., positive] - raw[..., negative]
        delta = captured.pop("delta")
        per_head = []
        for h, diff in enumerate(delta.chunk(attention.heads, dim=-1)):
            lo = h * diff.shape[-1]
            projection = attention.output.weight[:, lo:lo + diff.shape[-1]]
            altered = head(finish(rows, update + F.linear(diff, projection)))
            per_head.append((altered[..., positive] - altered[..., negative] - base) / STEP)
        gradients.append(torch.stack(per_head, dim=-1).reshape(-1, attention.heads).cpu().numpy().copy())
        logits.append(base.reshape(-1).cpu().numpy().copy())
        return encoded

    hooks = [attention.scaling.register_forward_hook(save_query),
             attention.output.register_forward_pre_hook(save_heads)]
    attention.attend, layer._finish = attend_with_perturbation, finish_with_sensitivities
    try:
        p = model.predict_proba(queries)[:, 1]
    finally:
        del attention.attend, layer._finish
        for hook in hooks:
            hook.remove()
    native = np.concatenate(logits)
    np.testing.assert_allclose(expit(native), p, atol=3e-5, rtol=0)
    return native, np.concatenate(gradients)


def train_gains(x, offset, target):
    def loss(coef):
        logits = offset + x @ coef
        objective = np.logaddexp(0, logits * (1 - 2 * target)).mean() + .001 * (coef @ coef)
        gradient = x.T @ (expit(logits) - target) / len(target) + .002 * coef
        return objective, gradient

    fit = minimize(loss, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B",
                   bounds=[(-np.log(2), np.log(2))] * x.shape[1], options={"ftol": 1e-12})
    assert fit.success
    return fit.x


def metrics(before, after, target):
    changed = (after >= .5) != (before >= .5)
    ok = (after >= .5) == target
    return dict(correct=int(ok.sum()), fixed=int((changed & ok).sum()), harmed=int((changed & ~ok).sum()),
                log_loss=float(-np.log(np.where(target, after, 1-after).clip(1e-10)).mean()))


def run():
    torch.set_num_threads(1)
    x, y, group, ids = load_manifest()
    incumbent_ids, truth, incumbent, _, later = load()
    np.testing.assert_array_equal(incumbent_ids, ids)
    np.testing.assert_array_equal(y, truth)
    with np.load(DESIGN / "design.npz") as layout:
        np.testing.assert_array_equal(ids, layout["ids"])
        fold = layout["folds"][0, :len(y)]
        permitted = ~layout["reserved"][:len(y)]
    cache = ROOT / "artifacts/causilo_head_temperature_d02"
    cache.mkdir(exist_ok=True)
    model = model_factory("causilo")()
    train_parts = []
    for k in range(4):
        train = np.flatnonzero(permitted & (fold != k))
        ask = np.flatnonzero(permitted & (fold == k))
        assert not np.isin(group[train], group[np.r_[ask, np.flatnonzero(later)]]).any()
        path = cache / f"fold{k}.npz"
        if not path.exists():
            model.fit(x.iloc[train], y[train])
            base, change = sensitivities(model, x.iloc[ask])
            np.savez_compressed(path, ids=ids[ask], train=train, logits=base, derivative=change)
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[ask])
            np.testing.assert_array_equal(z["train"], train)
            with np.load(ROOT / f"artifacts/causilo_d02/fold{k}.npz") as reference:
                np.testing.assert_array_equal(ids[ask], reference["ids"])
                np.testing.assert_allclose(expit(z["logits"]), reference["p"], atol=3e-5, rtol=0)
            train_parts.append((ask, z["logits"], z["derivative"]))
        print("Measured retrieval sensitivities for fold", k, len(ask), flush=True)
    rows, offset, features = (np.concatenate(v) for v in zip(*train_parts))
    np.testing.assert_array_equal(np.sort(rows), np.flatnonzero(permitted))
    gain = train_gains(features, offset, y[rows])
    held = np.flatnonzero(later)
    assert not np.isin(group[rows], group[held]).any()
    model.fit(x.iloc[np.sort(rows)], y[np.sort(rows)])
    layer, _, _ = last_layer(model)
    with np.load(ROOT / "artifacts/causilo_d02/fold4.npz") as reference:
        positions = {row: i for i, row in enumerate(reference["ids"])}
        idx = [positions[row] for row in ids[held]]
        np.testing.assert_array_equal(reference["ids"][idx], ids[held])
        before = reference["p"][idx]

    def apply_gains(module, args, output):
        return output * output.new_tensor(np.exp(gain)).reshape(1, -1, 1, 1)

    hook = layer.attention.scaling.register_forward_hook(apply_gains)
    try:
        after = model.predict_proba(x.iloc[held])[:, 1]
    finally:
        hook.remove()
    adjusted_logits = logit(np.clip(after, 1e-7, 1-1e-7)) - logit(np.clip(before, 1e-7, 1-1e-7))
    combined = expit(logit(np.clip(incumbent[held], 1e-7, 1-1e-7)) + adjusted_logits)
    report = dict(reference=59254610, design="Fit eight bounded per-head log gains to local sensitivity on 7,659 "
                  "earlier out-of-booking predictions, then evaluate the exact nonlinear retrieval update on reused later orders.",
                  earlier=len(rows), held=len(held), log_gains=gain.tolist(),
                  light_before=metrics(before, before, y[held]), light_after=metrics(before, after, y[held]),
                  incumbent=metrics(incumbent[held], incumbent[held], y[held]),
                  transferred=metrics(incumbent[held], combined, y[held]))
    print(json.dumps(report), flush=True)
    (ROOT / "reports/causilo_readout_d02/attention_temperature.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    run()
