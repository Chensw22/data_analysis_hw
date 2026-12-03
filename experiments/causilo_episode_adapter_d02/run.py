"""Fit low-rank residuals in the last attention block on booking-disjoint episodes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from time import monotonic

import numpy as np
from scipy.special import expit, logit
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.lightpfn_d02.run import DESIGN, load_manifest, model_factory
from scored_context_incumbent import load_cluster

OUT = ROOT / "reports/causilo_episode_adapter_d02"
SEED = 68113
EPISODES = 4
RANK = 2
STEPS = 12
LR = .002


class AttentionAdapter(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        size = width // heads
        self.value_down = nn.Parameter(torch.randn(heads, size, RANK) / size ** .5)
        self.value_up = nn.Parameter(torch.zeros(heads, RANK, size))
        self.output_down = nn.Linear(width, RANK, bias=False)
        self.output_up = nn.Linear(RANK, width, bias=False)
        nn.init.zeros_(self.output_up.weight)

    def values(self, x):
        # (..., heads, head_width). This modifies the native value weight per head as
        # V'_h = (I + B_h A_h) V_h. Keys and attention weights are unchanged.
        low = torch.einsum("...hd,hdr->...hr", x, self.value_down)
        return x + torch.einsum("...hr,hrd->...hd", low, self.value_up)

    def merge(self, x):
        return self.values(x.unflatten(-1, (self.value_down.size(0), -1))).flatten(-2)

    def output_delta(self, x):
        return self.output_up(self.output_down(x))

    def logits(self, bank, layer, head):
        rows, merged, order = bank
        adjusted = self.merge(merged)
        encoded = layer._finish(rows, layer.attention.output(adjusted) + self.output_delta(adjusted))
        raw = head(encoded)
        return raw[:, order[1]] - raw[:, order[0]]


def capture(model, x, y, train, ask):
    model.fit(x.iloc[train], y[train])
    engine = model._engine
    engine.model.requires_grad_(False)
    layer = engine.model.prediction.layers[-1]
    head = engine.model.prediction.head
    order = tuple(map(int, engine.state.dataset.ensemble.class_permutations[0][:2]))
    rows, merged = [], []
    finish = layer._finish

    def finish_and_save(query, update):
        rows.append(query.reshape(-1, query.size(-1)).cpu().numpy().copy())
        return finish(query, update)

    def save_merged(module, args):
        value = args[0]
        merged.append(value.reshape(-1, value.size(-1)).cpu().numpy().copy())

    hook = layer.attention.output.register_forward_pre_hook(save_merged)
    layer._finish = finish_and_save
    try:
        native = model.predict_proba(x.iloc[ask])[:, 1]
    finally:
        del layer._finish
        hook.remove()
    features = [torch.from_numpy(np.concatenate(v)) for v in (rows, merged)]
    assert all(len(v) == len(ask) for v in features)
    return (*features, order), native, layer, head


def native_adapter(model, x, ask, adapter):
    """Independently modify actual support values before the native attention operation."""
    attention = model._engine.model.prediction.layers[-1].attention
    original = attention.attend

    def attend(q, context, *args, **kwargs):
        values = adapter.values(context.value.transpose(-3, -2)).transpose(-3, -2).contiguous()
        return original(q, type(context)(context.key, values), *args, **kwargs)

    def update(module, args, result):
        return result + adapter.output_delta(args[0])

    hook = attention.output.register_forward_hook(update)
    attention.attend = attend
    try:
        return model.predict_proba(x.iloc[ask])[:, 1]
    finally:
        del attention.attend
        hook.remove()


def episode_rows(rows, group, fold):
    order = np.random.default_rng(SEED + fold).permutation(np.unique(group[rows])).tolist()
    members = {g: rows[group[rows] == g] for g in order}

    def take(count):
        chunks = []
        total = 0
        while total < count:
            selected = members[order.pop()]
            chunks.append(selected)
            total += len(selected)
        return np.sort(np.concatenate(chunks))

    return [(take(512), take(160)) for _ in range(EPISODES)]


def metrics(before, after, y):
    old, new = before >= .5, after >= .5
    changed = old != new
    return dict(correct=int((new == y).sum()), fixed=int((changed & (new == y)).sum()),
                harmed=int((changed & (new != y)).sum()),
                log_loss=float(-np.log(np.where(y, after, 1-after).clip(1e-10)).mean()))


def fingerprint(rows):
    return hashlib.sha256(np.asarray(rows, dtype="<i8").tobytes()).hexdigest()


def run_fold(k, x, y, group, top, train, ask, model):
    start = monotonic()
    episodes = episode_rows(train, group, k)
    outer_groups = set(group[ask])
    assert set(group[train]).isdisjoint(outer_groups)
    seen = set()
    saved = []
    indexes = {}
    diagnostics = []
    for j, (support, query) in enumerate(episodes):
        subgroups = set(group[support])
        queries = set(group[query])
        assert subgroups.isdisjoint(queries) and (subgroups | queries).isdisjoint(seen | outer_groups)
        seen.update(subgroups | queries)
        bank, native, layer, head = capture(model, x, y, support, query)
        if j == 0:
            torch.manual_seed(SEED)
            adapter = AttentionAdapter(layer.attention.width, layer.attention.heads)
        with torch.no_grad():
            zero = adapter.logits(bank, layer, head).sigmoid().numpy()
        np.testing.assert_allclose(zero, native, atol=3e-5, rtol=0)
        saved.append((bank, torch.from_numpy(y[query]).float()))
        indexes[f"support{j}"], indexes[f"query{j}"] = support, query
        diagnostics.append(dict(support=len(support), query=len(query), support_sha=fingerprint(support),
                                query_sha=fingerprint(query), zero_max_error=float(np.abs(zero-native).max())))
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=LR, weight_decay=.01)
    initial = [float(F.binary_cross_entropy_with_logits(adapter.logits(b, layer, head), t).detach()) for b,t in saved]
    grads = []
    for step in range(STEPS):
        bank, targets = saved[step % EPISODES]
        optimizer.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(adapter.logits(bank, layer, head), targets)
        loss.backward()
        gradients = {name: float(value.grad.norm()) for name, value in adapter.named_parameters()}
        assert gradients["value_up"] > 0 and gradients["output_up.weight"] > 0
        assert all(param.grad is None for param in model._engine.model.parameters())
        grads.append(gradients)
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.)
        optimizer.step()
    with torch.no_grad():
        final = [float(F.binary_cross_entropy_with_logits(adapter.logits(b, layer, head), t)) for b,t in saved]
    bank, before, layer, head = capture(model, x, y, train, ask)
    with torch.no_grad():
        after = adapter.logits(bank, layer, head).sigmoid().numpy()
        logits0 = head(layer._finish(bank[0], layer.attention.output(bank[1])))
        zero = (logits0[:,bank[2][1]] - logits0[:,bank[2][0]]).sigmoid().numpy()
    np.testing.assert_allclose(zero, before, atol=3e-5, rtol=0)
    probe = np.linspace(0, len(ask)-1, 48, dtype=int)
    native = native_adapter(model, x, ask[probe], adapter)
    np.testing.assert_allclose(native, after[probe], atol=3e-5, rtol=0)
    with np.load(ROOT / f"artifacts/causilo_d02/fold{k}.npz") as z:
        np.testing.assert_array_equal(train, z["train"])
        lookup = dict(zip(z["ids"], z["p"], strict=True))
    archive = np.array([lookup[value] for value in x.index[ask]])
    np.testing.assert_allclose(before, archive, atol=4e-5, rtol=0)
    delta = logit(np.clip(after.astype(float), 1e-7, 1-1e-7)) - logit(np.clip(before.astype(float), 1e-7, 1-1e-7))
    transfer = expit(logit(np.clip(top[ask], 1e-7, 1-1e-7)) + .5 * delta)
    np.savez_compressed(OUT / f"fold{k}.npz", ask=ask, before=before, after=after, labels=y[ask], incumbent=top[ask],
                        half_delta=transfer, full_train=train, **indexes)
    report = dict(rows=len(ask), outer_pool=len(train), outer_group_overlap=0, parameters=sum(p.numel() for p in adapter.parameters()),
                  episodes=diagnostics, first_gradient=grads[0], last_gradient=grads[-1],
                  mean_training_loss_before=float(np.mean(initial)), mean_training_loss_after=float(np.mean(final)),
                  independent_native_value_injection_rows=len(probe),
                  independent_native_value_max_error=float(np.abs(native-after[probe]).max()),
                  archive_light_max_error=float(np.abs(before-archive).max()), light_before=metrics(before,before,y[ask]),
                  light_after=metrics(before,after,y[ask]), incumbent=metrics(top[ask],top[ask],y[ask]),
                  incumbent_half_delta=metrics(top[ask],transfer,y[ask]), seconds=monotonic()-start)
    print(f"Fold {k}: {report['light_after']}, {report['incumbent_half_delta']}", flush=True)
    return report


def main():
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, group, ids = load_manifest()
    x.index = ids
    rid, labels, top, known, later = load_cluster()
    np.testing.assert_array_equal(ids, rid)
    np.testing.assert_array_equal(labels, y)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        fold, reserved = z["folds"][0, :len(y)], z["reserved"][:len(y)]
    report = dict(reference=59258194, model="Causilo 1.5 Light, CPU, seed 441, 15 features, no Name",
                  design="Completely disjoint booking groups across four training episodes, each with at least 512 "
                         "support and 160 query passengers; exclude the outer validation fold and all reserved bookings. "
                         "Frozen Q/K and all earlier layers, per-head rank-two value projection update, rank-two output "
                         "projection update. 12 AdamW steps at .002 in fixed cyclic episode order. Apply half of "
                         "the matched baseline logit delta to the scored incumbent; no validation tuning.",
                  historical_holdout_reused=True, folds={})
    model = model_factory("causilo")()
    for k, mask in [(4,later), (0,(fold == 0) & known)]:
        train = np.flatnonzero((fold != k) & ~reserved)
        ask = np.flatnonzero(mask)
        assert np.all(known[ask] & (fold[ask] == k))
        report["folds"][str(k)] = run_fold(k, x, y, group, top, train, ask, model)
        (OUT / "results.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
