"""Estimate the conditional joint law within sets of six passengers from different bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from scipy.spatial import cKDTree
from threadpoolctl import threadpool_limits
from experiments.labeled_anchor_triples_d05.worker import manifest
from experiments.booking_subset_energy_d05.design import inputs, affinities
from experiments.crossfit_name_effect_d05.run import scores
from experiments.receipt_heterogeneity_d05.evaluate import odds
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "matched_set_likelihood_d05"
REPORT = ROOT / "reports" / OUT.name
N = 6
BITS = 1 << np.arange(N)
STATES = ((np.arange(1 << N)[:, None] & BITS) > 0).astype(float)
K = STATES.sum(1).astype(int)
LEFT, RIGHT = np.triu_indices(N, 1)


def sample_sets(x, group, anchors, donors, repeat, seed):
    scale = x[donors].std(0).clip(0.23)
    _, nearest = cKDTree(x[donors] / scale).query(x[anchors] / scale, k=min(128, len(donors)), workers=1)
    rng = np.random.default_rng(seed)
    out = np.empty((len(anchors), repeat, N), int)
    for i, (query, local) in enumerate(zip(anchors, donors[nearest], strict=True)):
        local = local[group[local] != group[query]]
        _, pos = np.unique(group[local], return_index=True)
        choices = local[np.sort(pos)[:24]]
        out[i, :, 0] = query
        out[i, :, 1:] = rng.choice(choices, repeat * (N - 1), replace=False).reshape(repeat, N - 1)
    return out


def pair_features(parts, m, p, group_size):
    _, cat, age, bill = parts
    cats = cat[m]
    reg, _, charge = affinities(cats[:, :, :3], age[m], bill[m], LEFT, RIGHT)
    # Compare deck and side separately since an exact shared cabin is rare across bookings.
    cabin = cats[:, :, 2]
    deck = np.char.partition(cabin, "/")[:, :, 0]
    side = np.char.rpartition(cabin, "/")[:, :, 2]

    def same(values):
        return (values[:, LEFT] == values[:, RIGHT]) & (values[:, LEFT] != "?")

    extra = np.stack(
        [
            same(deck),
            same(side),
            group_size[m][:, LEFT] == group_size[m][:, RIGHT],
            np.exp(-3 * abs(p[m][:, LEFT] - p[m][:, RIGHT])),
        ],
        axis=2,
    )
    return np.concatenate([reg, charge, extra], axis=2)


def features(states, x, p, m, bonds):
    node = states @ x[m]
    pm = p[m]
    a, b = pm[:, LEFT], pm[:, RIGHT]
    pair = states[:, LEFT] * states[:, RIGHT]
    centered = pair[None] - states[None, :, LEFT] * b[:, None] - states[None, :, RIGHT] * a[:, None]
    return node, centered @ bonds / np.sqrt(N - 1)


def training(x, p, m, y, parts, size, seed):
    groups = y[m].sum(1).astype(int)
    rng = np.random.default_rng(seed)
    perm = np.take_along_axis(m, rng.random(m.shape).argsort(axis=1), axis=1)
    real = pair_features(parts, m, p, size)
    sham = pair_features(parts, perm, p, size)
    packets = []
    for k in range(1, N):
        chosen = groups == k
        if not chosen.any():
            continue
        rows = m[chosen]
        states = STATES[K == k]
        ix = (y[rows] @ BITS)[:, None] == (states @ BITS)[None]
        np.testing.assert_array_equal(ix.sum(1), np.ones(len(rows)))
        offset = odds(p[rows]) @ states.T
        node, link = features(states, x, p, rows, real[chosen])
        _, null = features(states, x, p, rows, sham[chosen])
        packets.append((offset, node, link, null, ix))
    return packets


def fit(packets, arm):
    data = []
    for offset, node, real, null, hit in packets:
        x = node if arm == "additive" else np.concatenate([node, real if arm == "pair" else null], axis=2)
        # Center within counts; the subtraction does not change conditional probabilities.
        x = x - x.mean(1, keepdims=True)
        data.append((offset, x, hit))

    def objective(b):
        loss = 0.0
        gradient = np.zeros(len(b))
        for offset, x, hit in data:
            logit = offset + x @ b
            loss += logsumexp(logit, axis=1).sum() - logit[hit].sum()
            diff = softmax(logit, axis=1) - hit
            gradient += x.reshape(-1, len(b)).T @ diff.ravel()
        return loss / N + 6 * (b @ b), gradient / N + 12 * b

    result = minimize(
        objective,
        np.zeros(data[0][1].shape[2]),
        jac=True,
        method="L-BFGS-B",
        options={"ftol": 1e-10, "maxiter": 160},
    )
    assert result.success, result.message
    return result.x


def decode(conditional, base, donor):
    count_log = np.stack([logsumexp(base[:, K == k], axis=1) for k in range(N + 1)], axis=1)
    joint = conditional + count_log[:, K]
    normalization = logsumexp(joint, axis=1)
    all_marg = logsumexp(joint[:, STATES[:, 0] == 1], axis=1) - normalization
    code = donor @ BITS[1:]
    row = np.arange(len(donor))
    known = np.stack([joint[row, code], joint[row, code + 1]], axis=1)
    conditioned = known[:, 1] - logsumexp(known, axis=1)
    proper = conditional[row[:, None], code[:, None] + np.arange(2)]
    return np.stack([np.exp(conditioned), np.exp(all_marg)]), proper


def forecast(x, p, m, y, parts, size, models):
    rows = m.reshape(-1, N)
    pred = []
    proper = []
    for start in range(0, len(rows), 192):
        ix = rows[start : start + 192]
        bonds = pair_features(parts, ix, p, size)
        node, edge = features(STATES, x, p, ix, bonds)
        base = odds(p[ix]) @ STATES.T
        add = np.concatenate([node, edge], axis=2)
        results = []
        quality = []
        for beta in models:
            val = base + (node if len(beta) == node.shape[-1] else add) @ beta
            normalizers = np.stack([logsumexp(val[:, K == k], axis=1) for k in range(N + 1)], axis=1)
            out, score = decode(val - normalizers[:, K], base, y[ix[:, 1:]].astype(int))
            results.append(out)
            quality.append(score)
        pred.append(results)
        proper.append(quality)
    probs = np.concatenate(pred, axis=2).reshape(len(models), 2, *m.shape[:2])
    quality = np.concatenate(proper, axis=1).reshape(len(models), *m.shape[:2], 2)
    return probs, quality


def verify():
    rng = np.random.default_rng(885)
    p = rng.uniform(0.02, 0.98, (16, N))
    base = odds(p) @ STATES.T
    normalizers = np.stack([logsumexp(base[:, K == k], axis=1) for k in range(N + 1)], axis=1)
    donors = rng.integers(0, 2, (len(p), N - 1))
    loc, _ = decode(base - normalizers[:, K], base, donors)
    np.testing.assert_allclose(loc, np.tile(p[:, 0], (2, 1)), atol=1e-12)
    # Constants within a count cancel out even when donor outcomes are observed.
    const = rng.normal(size=(len(p), N + 1))
    np.testing.assert_allclose(
        decode((base + const[:, K]) - (normalizers + const)[:, K], base, donors)[0], loc
    )


def run(tag, ids, y, x, grp, parts):
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
    prob, source = scores(tag, ids, t, q)
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            assert z["protocol"].item() == proto
            np.testing.assert_array_equal(z["source"], source)
        return
    p = np.full(len(ids), np.nan)
    p[np.r_[t, q]] = prob
    xx = np.column_stack([x, odds(np.nan_to_num(p, nan=0.5)).clip(-5, 5) / 2])
    size = np.bincount(grp)[grp]
    groups = np.random.default_rng(4921).permutation(np.unique(grp[t]))
    banks = [t[np.isin(grp[t], s)] for s in np.array_split(groups, 2)]
    items = []
    checks = []
    saved = {}
    for i, bank in enumerate(banks):
        other = banks[1 - i]
        train = sample_sets(xx, grp, bank, bank, 1, 417)[:, 0]
        ask = sample_sets(xx, grp, q, other, 3, 844)
        packets = training(xx, p, train, y, parts, size, 721)
        models = [fit(packets, name) for name in ("additive", "pair", "sham")]
        pred, quality = forecast(xx, p, ask, y, parts, size, models)
        items.append(pred)
        checks.append(quality)
        saved.update(
            {f"bank{i}": bank, f"train{i}": train, f"ask{i}": ask, f"donor_labels{i}": y[ask[:, :, 1:]]}
        )
        for j, model in enumerate(models):
            saved[f"weights{i}_{j}"] = model
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        p=items,
        quality=checks,
        source=source,
        protocol=proto,
        **saved,
    )
    tmp.replace(dest)
    print(tag, len(t), len(q), flush=True)


if __name__ == "__main__":
    verify()
    ids, y, *_ = load_booking_conformity()
    x, g, _ = manifest(ids)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        parts = inputs(ids)
        for tag in sys.argv[1:]:
            run(tag, ids, y, x, g, parts)
