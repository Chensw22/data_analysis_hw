"""Fit exact count-conditioned assignment energies on mixed training bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from catboost import CatBoostRanker, Pool
from scipy.optimize import minimize
from threadpoolctl import threadpool_limits
from experiments.booking_subset_energy_d05.design import OUT, REPORT, inputs, by_size, features
from experiments.receipt_heterogeneity_d05.evaluate import odds
from kaggle_workflow import sha256
from scored_context_incumbent import ART


def training(parts, blocks, y, teacher, perm):
    reg = []
    bill = []
    target = []
    offset = []
    starts = []
    for n, rows in blocks.items():
        for k, (s, r, b) in enumerate(features(rows, parts, perm, 3313), 1):
            use = y[rows].sum(1) == k
            if not use.any():
                continue
            a = rows[use]
            goal = (y[a][:, None, :] == s[None]).all(-1)
            np.testing.assert_array_equal(goal.sum(1), np.ones(len(a)))
            reg.append(r[use].reshape(-1, r.shape[2]))
            bill.append(b[use].reshape(-1, b.shape[2]))
            target.append(goal.ravel())
            offset.append((odds(teacher[a]) @ s.T).ravel())
            starts.append(np.tile(np.arange(len(s)) == 0, len(a)))
    return tuple(np.concatenate(v) for v in (reg, bill, target, offset, starts))


def estimate(x, target, offset, starts):
    starts = np.flatnonzero(starts)
    lengths = np.diff(np.r_[starts, len(x)])
    groups = np.repeat(np.arange(len(starts)), lengths)
    scale = x.std(0).clip(0.16)
    mean = x.mean(0)
    std = (x - mean) / scale
    reg = 36.0

    def objective(w):
        z = offset + std @ w
        peak = np.maximum.reduceat(z, starts)
        mass = np.exp(z - peak[groups])
        total = np.add.reduceat(mass, starts)
        loss = (peak + np.log(total)).sum() - z[target].sum()
        return loss + reg * (w @ w) / 2, std.T @ (mass / total[groups] - target) + reg * w

    result = minimize(
        objective, np.zeros(x.shape[1]), method="L-BFGS-B", jac=True, options={"maxiter": 250, "ftol": 1e-10}
    )
    assert result.success, result.message
    model = CatBoostRanker(
        loss_function="QuerySoftMax",
        iterations=260,
        depth=4,
        learning_rate=0.035,
        random_seed=193,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    )
    pool = Pool(x, label=target.astype(float), group_id=groups, baseline=offset)
    model.fit(pool)
    return result.x / scale, model


def predict(pair, table):
    shape = table.shape[:2]
    x = table.reshape(-1, table.shape[2])
    w, model = pair
    return np.stack([(x @ w).reshape(shape), model.predict(x, thread_count=2).reshape(shape)])


def run(tag, ids, y, t, q, parts):
    teacher_source = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            for key, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
                np.testing.assert_array_equal(z[key], val)
            assert z["source"].item() == sha256(teacher_source) and z["protocol"].item() == proto
        return
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    teacher = np.full(len(ids), np.nan)
    with np.load(teacher_source) as z:
        for key in ("support", "train"):
            np.testing.assert_array_equal(z[key], ids[t])
        teacher[t] = z["scores"]
        inner = z["inner"]
        for f in np.unique(inner):
            assert not np.intersect1d(ids[t[inner == f]].astype("U4"), ids[t[inner != f]].astype("U4")).size
    blocks = by_size(ids, t, require_complete=True)
    r, b, tar, off, start = training(parts, blocks, y, teacher, False)
    ref = estimate(r, tar, off, start)
    real = estimate(np.column_stack([r, b]), tar, off, start)
    rp, bp, tr, of, st = training(parts, blocks, y, teacher, True)
    for left, right in ((r, rp), (tar, tr), (off, of), (start, st)):
        np.testing.assert_array_equal(left, right)
    null = estimate(np.column_stack([rp, bp]), tr, of, st)
    payload = {}
    for n, rows in by_size(ids, q).items():
        payload[f"rows{n}"] = rows
        for k, (s, r, b) in enumerate(features(rows, parts, False, 3313), 1):
            full = np.concatenate([r, b], axis=2)
            pred = np.stack(
                [predict(model, table) for model, table in ((ref, r), (real, full), (null, full))]
            )
            # Count-specific intercepts cancel out of the conditional distribution.
            pred -= pred.mean(axis=-1, keepdims=True)
            payload[f"pred{n}_{k}"] = pred
            payload[f"states{n}_{k}"] = s
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        mixed_bookings=int(start.sum()),
        source=sha256(teacher_source),
        protocol=proto,
        **payload,
    )
    tmp.replace(dest)
    print(tag, int(start.sum()), len(tar), flush=True)


if __name__ == "__main__":
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as d:
        ids, y = d["ids"], d["y"]
    parts = inputs(ids)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[z["q"]])
                run(tag, ids, y, z["train"], z["q"], parts)
