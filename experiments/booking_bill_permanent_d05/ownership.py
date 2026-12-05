"""Separate the likelihood of one receipt owner's identity from the complete assignment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.booking_subset_energy_d05.design import inputs, by_size
from experiments.booking_bill_permanent_d05.worker import OUT, REPORT, person_y, fit, tensors
from experiments.booking_bill_permanent_d05.law import log_partition
from kaggle_workflow import sha256
from scored_context_incumbent import ART


def masked_table(parts, blocks):
    reg, _, _, fees = parts
    rows = []
    blind = []
    owned = []
    for n, m in blocks.items():
        x = reg[m]
        raw = fees[m]
        bill = np.where(np.isfinite(raw), np.log1p(raw), -1.0)
        total = np.where(np.isfinite(raw), raw, 0.0).sum(2)
        order = np.lexsort((*bill.transpose(2, 0, 1), total), axis=-1)
        bag = np.take_along_axis(bill, order[:, :, None], axis=1)
        flattened = np.pad(bag, ((0, 0), (0, 8 - n), (0, 0)), constant_values=-2.0).reshape(len(m), -1)
        anon = np.column_stack([np.full(len(m), n), x.mean(1), flattened])
        blind.append(np.column_stack([x.reshape(-1, x.shape[-1]), np.repeat(anon, n, axis=0)]))
        rows.append(m.ravel())
        owned.append(bill.reshape(-1, 5))
    v = np.concatenate(rows)
    i = np.argsort(v)
    return v[i], np.concatenate(blind)[i], np.concatenate(owned)[i]


def train_direct(y, parts, blocks, query):
    t, x, b = masked_table(parts, blocks)
    q, xx, bb = masked_table(parts, query)
    pred = []
    for features, test in ((x, xx), (np.column_stack([x, b]), np.column_stack([xx, bb]))):
        clf = CatBoostClassifier(
            iterations=450,
            depth=6,
            learning_rate=0.04,
            l2_leaf_reg=5,
            random_seed=441,
            thread_count=2,
            allow_writing_files=False,
            verbose=False,
        )
        clf.fit(features, y[t])
        pred.append(clf.predict_proba(test)[:, 1])
    return q, np.stack(pred)


def conditional(reg, bill, w):
    count, n, _ = reg.shape
    choices = np.stack([person_y(reg, np.full((count, n), c)) @ w @ bill.transpose(0, 2, 1) for c in (0, 1)])
    states = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    joint = []
    marg = []
    for start in range(0, len(states), 16):
        s = states[start : start + 16]
        mat = np.where(s[None, :, :, None], choices[1, :, None], choices[0, :, None])
        norm, grad = log_partition(mat, True)
        log_joint = mat.trace(axis1=-2, axis2=-1) - norm
        focal = np.log(grad.diagonal(axis1=-2, axis2=-1))
        assert (focal >= log_joint[:, :, None] - 1e-10).all() and (focal < 1e-10).all()
        if n == 2:
            np.testing.assert_allclose(focal, np.broadcast_to(log_joint[:, :, None], focal.shape), atol=1e-12)
        joint.append(log_joint)
        marg.append(focal)
    return np.concatenate(joint, axis=1), np.concatenate(marg, axis=1)


def run(tag, ids, y, parts):
    source = OUT / f"{tag}.npz"
    with np.load(source) as archive:
        t, q = archive["t"], archive["q"]
        np.testing.assert_array_equal(archive["ids"], ids[q])
        np.testing.assert_array_equal(archive["labels"], y[t])
        fake = y.copy()
        fake[t] = archive["fake"]
        reference = {int(k[3:]): archive[k][:, 0] for k in archive if k.startswith("law")}
    proto = sha256(REPORT / "ownership_protocol.json")
    path = OUT / f"{tag}_ownership.npz"
    if path.exists():
        with np.load(path) as z:
            assert z["source"].item() == sha256(source) and z["protocol"].item() == proto
        return
    train_blocks = by_size(ids, t, require_complete=True)
    query_blocks = by_size(ids, q)
    active, direct = train_direct(y, parts, train_blocks, query_blocks)
    train = tensors(parts, train_blocks)
    query = tensors(parts, query_blocks)
    payload = {}
    for j, target in enumerate((y, fake)):
        for i, comp in enumerate((False, True)):
            w = fit(train, target, comp)
            for n, (rows, reg, bill) in query.items():
                joint, focal = conditional(reg, bill, w)
                if not comp:
                    np.testing.assert_allclose(joint, reference[n][j], atol=1e-9)
                payload[f"whole{n}_{j}_{i}"] = joint
                payload[f"own{n}_{j}_{i}"] = focal
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        active=active,
        ids=ids[active],
        q=q,
        t=t,
        labels=y[t],
        direct=direct,
        source=sha256(source),
        protocol=proto,
        **payload,
    )
    tmp.replace(path)
    print(tag, len(active), flush=True)


if __name__ == "__main__":
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    parts = inputs(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag, ids, y, parts)
