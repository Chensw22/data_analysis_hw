"""Fit a conditional distribution over all passenger-bill bijections and its pairwise composite."""

from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.booking_bill_permanent_d05.law import log_partition, checks
from experiments.booking_subset_energy_d05.design import inputs, by_size, receipt_fields
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "booking_bill_permanent_d05"
REPORT = ROOT / "reports" / OUT.name


def tensors(parts, blocks):
    reg, _, _, raw = parts
    result = {}
    for n, rows in blocks.items():
        bill, _, _ = receipt_fields(raw[rows])
        person = np.concatenate([np.ones((*rows.shape, 1)), reg[rows]], axis=-1)
        # All feasible assignments use every bill exactly once.
        bill -= bill.mean(axis=1, keepdims=True)
        result[n] = (rows, person, bill)
    return result


def person_y(person, y):
    return np.concatenate([person, person * (2 * y[..., None].astype(float) - 1)], axis=-1)


def fit(data, y, composite):
    tables = []
    for n, (rows, reg, bill) in data.items():
        x = person_y(reg, y[rows])
        i, j = np.array(list(combinations(range(n), 2))).T
        # In the pairwise arm the observed matching competes only with the swapped one.
        if composite:
            tables.append((n, x[:, i] - x[:, j], bill[:, i] - bill[:, j]))
        else:
            tables.append((n, x, bill))
    dim = (x.shape[-1], bill.shape[-1])

    def objective(weights):
        w = weights.reshape(dim)
        val = 20 * (weights @ weights)
        grad = 40 * w.copy()
        for n, a, b in tables:
            aw = a @ w
            if composite:
                z = np.sum(aw * b, axis=-1)
                l = np.logaddexp(0.0, -z) / (n - 1)
                d = -expit(-z) / (n - 1)
                grad += a.reshape(-1, dim[0]).T @ (b * d[:, :, None]).reshape(-1, dim[1])
            else:
                scores = aw @ b.transpose(0, 2, 1)
                norm, posterior = log_partition(scores, True)
                l = norm - scores.trace(axis1=1, axis2=2)
                residual = (posterior - np.eye(n)) @ b
                grad += a.reshape(-1, dim[0]).T @ residual.reshape(-1, dim[1])
            val += l.sum()
        return val, grad.ravel()

    fit = minimize(
        objective, np.zeros(np.prod(dim)), jac=True, method="L-BFGS-B", options=dict(maxiter=170, ftol=1e-9)
    )
    assert fit.success, fit.message
    return fit.x.reshape(dim)


def energies(person, bill, w, composite):
    count, n, _ = person.shape
    states = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    score = np.stack([person_y(person, np.full((count, n), c)) @ w @ bill.transpose(0, 2, 1) for c in (0, 1)])
    # Enumerate outcomes; integrate receipt permutations with the subset recursion.
    parts = []
    for start in range(0, len(states), 16):
        s = states[start : start + 16]
        mat = np.where(s[None, :, :, None], score[1, :, None], score[0, :, None])
        if composite:
            ia, ib = np.array(list(combinations(range(n), 2))).T
            contrast = mat[:, :, ia, ia] + mat[:, :, ib, ib] - mat[:, :, ia, ib] - mat[:, :, ib, ia]
            log_prob = -np.logaddexp(0.0, -contrast).sum(-1) / (n - 1)
        else:
            log_prob = mat.trace(axis1=-2, axis2=-1) - log_partition(mat)
        parts.append(log_prob)
    return np.concatenate(parts, axis=1)


def run(tag, ids, y, parts):
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as ref:
        t, q = ref["train"], ref["q"]
        np.testing.assert_array_equal(ids[q], ref["ids"])
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    path = OUT / f"{tag}.npz"
    protocol = sha256(REPORT / "protocol.json")
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["t"], t)
            np.testing.assert_array_equal(z["q"], q)
            assert z["protocol"].item() == protocol
        return
    training = tensors(parts, by_size(ids, t, require_complete=True))
    query = tensors(parts, by_size(ids, q))
    fake = y.copy()
    rng = np.random.default_rng(2463)
    for n, (rows, *_) in training.items():
        fake[rows] = np.take_along_axis(y[rows], rng.random(rows.shape).argsort(axis=1), axis=1)
        np.testing.assert_array_equal(y[rows].sum(1), fake[rows].sum(1))
    scores = {n: [] for n in query}
    for target in (y, fake):
        for composite in (False, True):
            w = fit(training, target, composite)
            for n, (_, reg, bill) in query.items():
                scores[n].append(energies(reg, bill, w, composite))
    payload = {f"rows{n}": record[0] for n, record in query.items()}
    for n, items in scores.items():
        payload[f"law{n}"] = np.stack(items).reshape(2, 2, *items[0].shape)
        assert (payload[f"law{n}"] < 1e-10).all()
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, q=q, ids=ids[q], labels=y[t], fake=fake[t], protocol=protocol, **payload)
    tmp.replace(path)
    print(tag, flush=True)


if __name__ == "__main__":
    checks()
    OUT.mkdir(exist_ok=True)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    parts = inputs(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag, ids, y, parts)
