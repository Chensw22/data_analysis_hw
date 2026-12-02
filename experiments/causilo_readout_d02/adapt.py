"""Fit an anchored last-layer update to Causilo's booking-disjoint hidden activations."""
import json
from pathlib import Path
import resource
import sys

import numpy as np
from scipy.special import expit, logit
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments/lightpfn_d02"))
from run import DESIGN, load_manifest, model_factory


def encode(model, x, y, train, ask):
    model.fit(x.iloc[train], y[train])
    engine = model._engine
    engine.model.requires_grad_(False)
    layer = engine.model.prediction.head.output
    order, = engine.state.dataset.ensemble.class_permutations
    negative, positive = order[:2]
    arrays = []

    def capture(module, inputs, output):
        arrays.append(inputs[0].detach().reshape(-1, layer.in_features).cpu().float().numpy().copy())

    hook = layer.register_forward_hook(capture)
    try:
        probability = model.predict_proba(x.iloc[ask])[:, 1]
    finally:
        hook.remove()
    hidden = np.concatenate(arrays)
    weight = (layer.weight[positive] - layer.weight[negative]).detach().cpu().numpy()
    bias = float(layer.bias[positive] - layer.bias[negative])
    logits = hidden @ weight + bias
    np.testing.assert_allclose(expit(logits), probability, atol=2e-5, rtol=0)
    # Light uses one fixed class order. Orient features so a shared update is in native output space.
    sign = 1 if positive > negative else -1
    return sign * hidden, logits, probability, (int(negative), int(positive))


def adapt(hidden, logits, labels, train, ask):
    vec = torch.zeros(hidden.shape[1] + 1, dtype=torch.float64, requires_grad=True)
    tr = torch.tensor(hidden[train], dtype=torch.float64)
    b = torch.tensor(logits[train], dtype=torch.float64)
    target = torch.tensor(labels[train], dtype=torch.float64)
    optimizer = torch.optim.LBFGS([vec], lr=1, max_iter=90, tolerance_grad=1e-9, line_search_fn="strong_wolfe")

    def train_loss():
        optimizer.zero_grad()
        changed = b + tr @ vec[:-1] + vec[-1]
        loss = F.binary_cross_entropy_with_logits(changed, target) + .025 * vec.square().sum()
        loss.backward()
        return loss

    initial = float(train_loss().detach())
    grad = float(vec.grad.norm())
    assert grad > 0 and np.isfinite(grad)
    optimizer.step(train_loss)
    final = float(train_loss().detach())
    assert final < initial
    result = vec.detach().numpy()
    prediction = logits[ask] + hidden[ask] @ result[:-1] + result[-1]
    return prediction, dict(parameters=len(result), initial_gradient=grad, initial_objective=initial,
                            final_objective=final, update_norm=float(torch.linalg.vector_norm(vec.detach())))


def measure(logits, target):
    return {"correct": int(((logits >= 0) == target).sum()),
            "log_loss": float(np.logaddexp(0, logits * np.where(target, -1, 1)).mean())}


def run():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    model = model_factory("causilo")()
    x, y, groups, ids = load_manifest()
    n = len(y)
    with np.load(DESIGN / "design.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(y, z["y"])
        np.testing.assert_array_equal(groups, z["group"])
        assignment, reserved = z["folds"][0], z["reserved"]
    with np.load(ROOT / "artifacts/dec02_audit_exact_profile_donors/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        np.testing.assert_array_equal(y, z["y"])
        later, old = z["later"], z["parent"]
    with np.load(ROOT / "artifacts/causilo_full_d02/aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        public_logits = logit(z["causilo_full"][:n].clip(1e-8, 1-1e-8)) + np.where(old[:n], np.log(2), -np.log(2))
    train = np.flatnonzero(~reserved[:n])
    held = np.flatnonzero(later)
    assert not np.isin(groups[train], groups[held]).any()
    query_fold = 4
    assert (assignment[held] == query_fold).all()
    saved = {}
    archived = ROOT / "artifacts/causilo_d02"
    # Use the same 2,048-row Light context sampler as the published local benchmark.
    for fold in range(5):
        context = np.flatnonzero(~reserved[:n] & (assignment[:n] != fold))
        ask = np.flatnonzero((assignment[:n] == fold) & ~reserved[:n]) if fold != query_fold else held
        assert not np.isin(groups[context], groups[np.r_[held, ask]]).any()
        if fold == 0:
            smoke = encode(model, x, y, context[:128], ask[:32])
            _, check = adapt(smoke[0], smoke[1], y[ask[:32]], np.arange(24), np.arange(24, 32))
            print("Gradient smoke", check, "peak RSS", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, flush=True)
        hidden, logits, probability, order = encode(model, x, y, context, ask)
        with np.load(archived / f"fold{fold}.npz") as prediction:
            np.testing.assert_array_equal(context, prediction["train"])
            location = np.searchsorted(np.flatnonzero(assignment == fold), ask)
            np.testing.assert_array_equal(ids[ask], prediction["ids"][location])
            np.testing.assert_allclose(probability, prediction["p"][location], atol=3e-5, rtol=0)
        saved[fold] = (ask, hidden, logits, order)
        print("Light frozen head", fold, len(ask), order, flush=True)
    tr = np.concatenate([saved[k][0] for k in range(4)])
    np.testing.assert_array_equal(np.sort(tr), train)
    sample = np.r_[tr, held]
    order_set = {tuple(v[3]) for v in saved.values()}
    assert len(order_set) == 1
    hidden = np.concatenate([v[1] for v in saved.values()])
    logits = np.concatenate([v[2] for v in saved.values()])
    t, q = np.arange(len(tr)), np.arange(len(tr), len(sample))
    models = {"frozen": logits[q], "published_blend": public_logits[held]}
    checks = {}
    for name, representation in (("calibrated", logits[:, None]), ("adapted_last_layer", hidden)):
        out, diagnostics = adapt(representation, logits, y[sample], t, q)
        models[name], checks[name] = out, diagnostics
    models["transferred_update_to_public_blend"] = public_logits[held] + models["adapted_last_layer"] - logits[q]
    result = {k: measure(a, y[held]) for k, a in models.items()}
    report = {"checkpoint": "nums-ai/causilo-1.5", "mode": "light, 1 member, 2048 context", "frozen_head": "prediction.head.output",
              "adaptation_rows":len(tr), "test_rows":len(held),"native_class_order": list(saved[0][3]),
              "design": "Fit a binary output row difference and intercept against frozen GELU head activations with an L2 anchor of 0.025. "
                        "Extraction and adaptation exclude all later bookings. Earlier output features use four out-of-booking contexts. "
                        "Baseline Causilo and its native probabilities were reconstructed in all five folds; the two-parameter calibration "
                        "uses exactly the same training rows and penalty. The late set is historically reused.",
              "smoke": check, "checks": checks, "results": result,
              "peak_rss_bytes_macos":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss}
    folder = ROOT / "reports/causilo_readout_d02"
    folder.mkdir(exist_ok=True)
    (folder / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    run()
