"""Preserve the first and diagonal second derivatives of a regional classification loss in half the context."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_cluster_context_d02.geometry import distances, manifest_coordinates
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows, odds, teacher
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/gradient_context_d06"
REPORT = ROOT / "reports" / OUT.name
NAMES = ("geometry", "supervised", "shuffled", "full")


def gradients(phi, labels, teacher_p):
    gradient = (teacher_p - labels)[:, None] * phi
    curvature = (teacher_p * (1 - teacher_p))[:, None] * phi**2
    blocks = [a / np.sqrt(np.square(a).sum(axis=1).mean()) for a in (gradient, curvature)]
    return np.column_stack(blocks)


def select_half(features, pairs, labels):
    left, right = pairs.T
    difference = (features[left] - features[right]) * 0.5
    error = np.zeros(features.shape[1])
    chosen = np.empty(len(pairs), dtype=int)
    for i, (a, b) in enumerate(pairs):
        if labels[a] != labels[b] or error @ difference[i] <= 0:
            chosen[i] = a
            error += difference[i]
        else:
            chosen[i] = b
            error -= difference[i]
    assert len(np.unique(chosen)) == 2048
    np.testing.assert_allclose(error / len(chosen), features[chosen].mean(0) - features.mean(0), atol=2e-13)
    return chosen


def readout(phi, eta, labels, take, ask):
    fit = phi[take]
    offset = eta[take]
    target = labels[take]
    penalty = 0.004 * len(take)

    def loss(beta):
        score = offset + fit @ beta
        return (
            np.logaddexp(0, score).sum() - target @ score + penalty * (beta @ beta) / 2,
            fit.T @ (expit(score) - target) + penalty * beta,
        )

    result = minimize(
        loss, np.zeros(fit.shape[1]), jac=True, method="L-BFGS-B", options={"maxiter": 160, "ftol": 1e-13}
    )
    assert result.success, result.message
    return expit(eta[ask] + phi[ask] @ result.x)


def region(fields, probs, labels, count, seed):
    rng = np.random.default_rng(seed)
    train = np.arange(count)
    ask = np.arange(count, len(fields))
    assert count == 4096
    a, b = rng.choice(train, (2, 1024))
    bandwidth = np.median(np.linalg.norm(fields[a] - fields[b], axis=1))
    phase = fields @ rng.normal(size=(fields.shape[1], 64)) / bandwidth
    phi = np.column_stack([np.ones(len(fields)), np.cos(phase), np.sin(phase)])
    risk = probs[:count]
    octile = np.searchsorted(np.quantile(risk, np.arange(1, 8) / 8), risk)
    linear = fields[:count] @ rng.normal(size=fields.shape[1])
    pairs = np.lexsort((linear, octile, labels)).reshape(-1, 2)
    pairs = pairs[rng.permutation(len(pairs))]
    assert np.sum(labels[pairs[:, 0]] != labels[pairs[:, 1]]) <= 1
    null = risk.copy()
    cells = 4 * labels + octile // 2
    for c in np.unique(cells):
        use = np.flatnonzero(cells == c)
        null[use] = rng.permutation(risk[use])
    signature = gradients(phi[:count], labels, risk)
    selected = [
        select_half(z, pairs, labels) for z in (phi[:count], signature, gradients(phi[:count], labels, null))
    ]
    assert len({int(labels[ix].sum()) for ix in selected}) == 1
    errors = [np.linalg.norm(signature[ix].mean(0) - signature.mean(0)) for ix in selected]
    p = [readout(phi, odds(probs), labels, ix, ask) for ix in [*selected, train]]
    return np.stack(p), np.stack(selected), errors


def run(tag, x, y, ids):
    t, q = get_rows(tag)
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    p, sources = teacher(tag, ids, t, q)
    fields = manifest_coordinates(x, t)
    d, route = distances(x, t, q)
    pools = np.sort(np.argsort(d, axis=0, kind="stable")[:4096].T, axis=1)
    if not tag.startswith("alt"):
        previous = ROOT / "artifacts/causilo_joint_4096_d05" / f"{tag}.npz"
        with np.load(previous) as z:
            np.testing.assert_array_equal(np.sort(t[pools], axis=1), z["pools"])
            np.testing.assert_array_equal(route, z["route"])
            np.testing.assert_array_equal(ids[q], z["ids"])
    prediction = np.full((4, len(q)), np.nan)
    supports, errors = [], []
    for i, pool in enumerate(pools):
        take = np.flatnonzero(route == i)
        aligned = np.r_[pool, len(t) + take]
        rows = np.r_[t[pool], q[take]]
        result, selected, discrepancy = region(fields[rows], p[aligned], y[t[pool]], len(pool), 5801 + i)
        prediction[:, take] = result
        supports.append(t[pool[selected]])
        errors.append(discrepancy)
    assert np.isfinite(prediction).all()
    path = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        path,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        support=supports,
        route=route,
        p=prediction,
        error=errors,
        teacher=sources,
        protocol=sha256(REPORT / "protocol.json"),
    )
    path.replace(OUT / f"{tag}.npz")


def evaluate(tags, ids, y, base, mask, later):
    raw = np.full((4, len(y)), np.nan)
    parents = np.full(len(y), np.nan)
    errors = []
    for tag in tags:
        t, q = get_rows(tag)
        with np.load(OUT / f"{tag}.npz") as z:
            for key, expected in (
                ("q", q),
                ("ids", ids[q]),
                ("t", t),
                ("labels", y[t]),
                ("protocol", sha256(REPORT / "protocol.json")),
            ):
                np.testing.assert_array_equal(z[key], expected)
            raw[:, q] = z["p"]
            errors.extend(z["error"])
        parents[q] = references(tag, ids, y, base)["four_model"] if tag.startswith("alt") else base[q]
    np.testing.assert_array_equal(np.isfinite(raw), np.broadcast_to(mask, raw.shape))
    output = {"mean_gradient_error": dict(zip(NAMES[:3], np.mean(errors, axis=0).tolist(), strict=True))}
    for name, rows in (("overall", mask), ("later", later)):
        pred, ref, target = raw[:, rows], parents[rows], y[rows]
        output[name] = {
            k: dict(
                native=comparison(target, pred[0], v),
                transfer=comparison(target, ref, replay(ref, pred[0], v, 0.25, 1e-7)),
                mean_abs_gap_to_full=float(np.abs(v - pred[-1]).mean()),
            )
            for k, v in zip(NAMES, pred, strict=True)
        }
    return output


def main():
    x, y, _, ids = load_manifest()
    roster, labels, members, known, later = load_members()
    np.testing.assert_array_equal(roster, ids)
    np.testing.assert_array_equal(labels, y)
    base = members.mean(0)
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] != "report":
        for tag in sys.argv[1:]:
            run(tag, x, y, ids)
            print(tag, flush=True)
        return
    result = {"protocol": sha256(REPORT / "protocol.json")}
    for prefix in ("fold", "alt"):
        tags = [f"{prefix}{k}" for k in range(5)]
        if not all((OUT / f"{tag}.npz").exists() for tag in tags):
            continue
        part = evaluate(tags, ids, y, base, known if prefix == "fold" else np.ones(len(y), bool), later)
        s, null = part["overall"]["supervised"], part["overall"]["shuffled"]
        part["positive_transfer"] = (
            s["transfer"]["net"] > max(0, null["transfer"]["net"])
            and part["later"]["supervised"]["transfer"]["net"] >= 0
            and (s["native"]["net"] > 0 or s["native"]["after_log_loss"] < s["native"]["before_log_loss"])
        )
        part["closer_to_full"] = s["mean_abs_gap_to_full"] < min(
            null["mean_abs_gap_to_full"], part["overall"]["geometry"]["mean_abs_gap_to_full"]
        )
        result[prefix] = part
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        {k: (v["positive_transfer"], v["closer_to_full"]) for k, v in result.items() if isinstance(v, dict)}
    )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
