"""Estimate reproducible components of three scored log-odds updates from paired readouts."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, logit
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_exception_d05 import conditional
from experiments.receipt_pair_density_d05.interaction import forecast as receipt
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.subclass_evidence_d05.readout import forecast as difficulty
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/replicated_score_fusion_d06"
REPORT = ROOT / "reports" / OUT.name
SEEDS = (1657, 9013)


def odds(p):
    return logit(p.clip(1e-7, 1 - 1e-7))


def exception(tag, ids, y, t, q, state):
    with (
        np.load(conditional.OUT / f"{tag}_inner_trees.npz") as inner,
        np.load(conditional.OUT / f"{tag}_tree.npz") as outer,
    ):
        np.testing.assert_array_equal(inner["ids"], ids[t])
        np.testing.assert_array_equal(inner["labels"], y[t])
        np.testing.assert_array_equal(outer["train"], ids[t])
        np.testing.assert_array_equal(outer["ids"], ids[q])
        p, it = inner["p"], inner["inner"]
        offset, d = conditional.features(
            np.column_stack([outer[k] for k in ("direct", "receipt", "sleep")])
        )
    x = conditional.design(d, state[q], "conditional")

    def estimate(ix):
        return x @ conditional.fit_coeffs(
            p[ix], y[t[ix]], state[t[ix]], it[ix], "conditional"
        )

    full = estimate(np.arange(len(t)))
    with np.load(conditional.OUT / f"{tag}_conditional.npz") as z:
        np.testing.assert_allclose(
            expit(offset + full), z["conditional"], atol=2e-10, rtol=1e-10
        )
    group = ids[t].astype("U4")
    a, b = next(GroupKFold(2, shuffle=True, random_state=4451).split(t, groups=group))
    assert not np.isin(group[a], group[b]).any()
    return np.stack([estimate(a), estimate(b)]), full


def components(tag, ids, y, state, members):
    t, q = get_rows(tag)
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    x, exact = exception(tag, ids, y, t, q, state)
    restored = [exact]
    data = [x]
    ratios = []
    for source in ("first", "second", "pooled"):
        old, new, _ = difficulty(tag, ids, y, q, source)
        ratios.append(odds(new[0]) - odds(old[0]))
    data.append(np.stack(ratios[:2]))
    restored.append(ratios[2])
    ratios = []
    for second in (False, True):
        old, new, *_ = receipt(tag, ids, y, t, q, second=second)
        ratios.append(odds(new[0]) - odds(old))
    data.append(np.stack(ratios))
    restored.append(ratios[0])
    actual = odds(members[1:, q]) - odds(members[0, q])
    released_weights = np.array([0.25, 0.5, 0.25])[:, None]
    np.testing.assert_allclose(actual, released_weights * np.stack(restored), atol=2e-8, rtol=1e-8)
    return q, np.stack(data, axis=-1)


def moments(a, b):
    avg = (a + b) / 2
    diff = (a - b) / 2
    return (
        avg.mean(0),
        avg.T @ avg / len(avg),
        diff.mean(0),
        diff.T @ diff / len(diff),
    )


def operator(m):
    mean, second, offset, noise_second = m
    total = second - np.outer(mean, mean)
    noise = noise_second - np.outer(offset, offset)
    eig, basis = np.linalg.eigh(total)
    eig = eig.clip(1e-9)
    root = (basis * eig**0.5) @ basis.T
    inv = (basis * eig**-0.5) @ basis.T
    ev, v = np.linalg.eigh(inv @ noise @ inv)
    reliability = 1 - ev.clip(0, 1)
    transform = (root @ v * reliability) @ v.T @ inv
    return mean, transform, reliability


def readout(a, b, q, state, tr, ref, seed):
    rng = np.random.default_rng(seed)
    bins = np.digitize(ref[tr], np.quantile(ref[tr], [0.2, 0.4, 0.6, 0.8]))
    groups = state[tr] * 5 + bins
    perm = tr.copy()
    for v in np.unique(groups):
        ix = np.flatnonzero(groups == v)
        perm[ix] = rng.permutation(tr[ix])
    average = (a[q] + b[q]) / 2
    result = [average]
    ops = []
    for bank in (tr, perm):
        root = moments(a[tr], b[bank])
        pred = np.empty_like(average)
        detail = []
        for k in np.unique(state[q]):
            use = state[tr] == k
            ask = state[q] == k
            n = use.sum()
            if n:
                local = moments(a[tr[use]], b[bank[use]])
                m = [
                    (n * l + 128 * g) / (n + 128)
                    for l, g in zip(local, root, strict=True)
                ]
            else:
                m = root
            mean, op, reliability = operator(m)
            pred[ask] = (average[ask] - mean) @ op.T + mean
            detail.append(
                dict(
                    state=int(k),
                    count=int(n),
                    mean=mean.tolist(),
                    operator=op.tolist(),
                    eigen_reliability=reliability.tolist(),
                )
            )
        result.append(pred)
        ops.append(detail)
    return np.stack(result), ops


def verify():
    rng = np.random.default_rng(6071)
    a = rng.normal(size=(150, 3)) @ np.array([[2, 0, 0], [0.2, 1, 0], [1, 0.4, 1]])
    mean, op, _ = operator(moments(a, a))
    np.testing.assert_allclose((a - mean) @ op.T + mean, a, atol=2e-12)
    t = np.array([[2, 0.4, -0.1], [0.4, 1, 0.15], [-0.1, 0.15, 0.8]])
    noise = np.diag([0.4, 0.15, 0.63])
    _, op, _ = operator((np.zeros(3), t, np.zeros(3), noise))
    np.testing.assert_allclose(op, (t - noise) @ np.linalg.inv(t), atol=2e-12)


def estimate(tag, q, replicas, state, ids, members, seed):
    groups = ids[q].astype("U4")
    strata = state[q]
    val = np.full((3, len(q), 3), np.nan)
    splits = np.full(len(q), -1)
    info = []
    for j, (tr, ask) in enumerate(
        GroupKFold(3, shuffle=True, random_state=seed).split(q, groups=groups)
    ):
        assert not np.isin(groups[tr], groups[ask]).any()
        val[:, ask], ops = readout(
            *replicas, ask, strata, tr, members[0, q], seed + 31 * j
        )
        info.append(ops)
        splits[ask] = j
    assert np.isfinite(val).all() and (splits >= 0).all()
    pred = replay(members[0, q], 0.5, expit(val.sum(-1)), 0.25, 1e-7)
    path = OUT / f"{tag}_{seed}.npz"
    np.savez_compressed(
        path,
        q=q,
        ids=ids[q],
        replicas=replicas,
        state=strata,
        base=members[0, q],
        split=splits,
        increments=val,
        pred=pred,
        operators=json.dumps(info),
        protocol=sha256(REPORT / "protocol.json"),
    )
    with np.load(path) as z:
        mean = z["replicas"].mean(0)
        restored = np.empty_like(mean)
        stored = json.loads(z["operators"].item())
        for j, ops in enumerate(stored):
            for s in ops[0]:
                rows = (z["split"] == j) & (z["state"] == s["state"])
                mu = np.array(s["mean"])
                restored[rows] = (mean[rows] - mu) @ np.array(s["operator"]).T + mu
        np.testing.assert_allclose(restored, z["increments"][1], atol=2e-13)
        np.testing.assert_array_equal(
            z["pred"][1] >= 0.5,
            replay(z["base"], 0.5, expit(restored.sum(1)), 0.25, 1e-7) >= 0.5,
        )
    return pred, val, path


def main():
    verify()
    ids, y, members, known, late = load_members()
    center = members.mean(0)
    x, labels, _, roster = conditional.load_manifest()
    np.testing.assert_array_equal(ids, roster)
    np.testing.assert_array_equal(y, labels)
    flags = conditional.rules(x)
    state = 2 * flags["receipt"].astype(int) + flags["sleep"].astype(int)
    folds = [components(f"fold{k}", ids, y, state, members) for k in range(5)]
    result = dict(protocol=sha256(REPORT / "protocol.json"), seeds={})
    for seed in SEEDS:
        held = np.full((3, len(y)), np.nan)
        files = {}
        for k, (q, replicas) in enumerate(folds):
            p, _, path = estimate(f"fold{k}", q, replicas, state, ids, members, seed)
            held[:, q] = p
            files[str(k)] = sha256(path)
        np.testing.assert_array_equal(
            np.isfinite(held), np.broadcast_to(known, held.shape)
        )
        record = dict(files=files)
        for scope, m in (("overall", known), ("later", late)):
            ix = np.flatnonzero(m)
            record[scope] = {
                k: comparison(y[ix], center[ix], v[ix])
                for k, v in zip(("unshrunk", "actual", "sham"), held, strict=True)
            }
            record[scope]["individual_correct"] = [
                int(((p[ix] >= 0.5) == y[ix]).sum()) for p in members
            ]
        grp = record["overall"]
        record["passed"] = (
            grp["actual"]["net"] > max(0, grp["sham"]["net"], grp["unshrunk"]["net"])
            and grp["actual"]["correct_after"] >= max(grp["individual_correct"])
            and record["later"]["actual"]["net"] >= 0
        )
        result["seeds"][str(seed)] = record
        print(
            seed,
            {k: v["net"] for k, v in grp.items() if isinstance(v, dict)},
            record["passed"],
            flush=True,
        )
    result["eligible"] = all(z["passed"] for z in result["seeds"].values())
    if result["eligible"]:
        q, replicas = components("full", ids, y, state, members)
        p, val, path = estimate("full", q, replicas, state, ids, members, SEEDS[0])
        result["full"] = sha256(path)
        freeze(
            ids[q],
            members[0, q],
            np.full(len(q), 0.5),
            expit(val[1].sum(1)),
            p[1],
            result,
            version="rank_first_replicated_score_fusion",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
