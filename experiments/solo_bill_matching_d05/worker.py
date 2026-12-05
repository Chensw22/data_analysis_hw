"""Fit conditional whole-receipt matching on sets of solo passengers with similar budgets."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.booking_bill_permanent_d05.law import log_partition
from experiments.booking_bill_permanent_d05.worker import fit as exact_fit, person_y, tensors
from experiments.booking_subset_energy_d05.design import inputs
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "solo_bill_matching_d05"
REPORT = ROOT / "reports" / OUT.name


def groups_for_training(s, home, total, rng):
    partitions = []
    strata = []
    for h in np.unique(home[s]):
        sub = s[home[s] == h]
        order = sub[np.argsort(total[sub], kind="stable")]
        assert len(order) >= 12
        cells = np.array_split(order, max(1, len(order) // 32))
        strata.extend(cells)
        for cell in cells:
            for _ in range(3):
                rr = rng.permutation(cell)
                partitions.append(rr[: len(rr) // 4 * 4].reshape(-1, 4))
    return np.concatenate(partitions), strata


def match(s, ix, home, total, rng, excluded=None):
    anchors = np.empty((len(ix), 4, 3), int)
    for i, row in enumerate(ix):
        same = s[home[s] == home[row]]
        near = same[np.argsort(abs(total[same] - total[row]), kind="stable")[:48]]
        if excluded is not None:
            near = near[~np.isin(near, excluded[i])]
        anchors[i] = rng.choice(near, 12, replace=False).reshape(4, 3)
    assert np.isin(anchors, s).all() and (home[ix, None, None] == home[anchors]).all()
    assert np.all(np.diff(np.sort(anchors.reshape(len(ix), -1), axis=1), axis=1) > 0)
    return anchors


def independent_fit(table, y):
    rows, reg, b = table[4]
    x = person_y(reg, y[rows])
    size = (x.shape[-1], b.shape[-1])

    def objective(flat):
        w = flat.reshape(size)
        score = (x @ w) @ b.transpose(0, 2, 1)
        nll = logsumexp(score, axis=-1) - score.diagonal(axis1=1, axis2=2)
        residual = (softmax(score, axis=-1) - np.eye(4)) @ b
        grad = x.reshape(-1, size[0]).T @ residual.reshape(-1, size[1])
        return nll.sum() + 20 * (flat @ flat), grad.ravel() + 40 * flat

    res = minimize(
        objective, np.zeros(np.prod(size)), jac=True, method="L-BFGS-B", options=dict(maxiter=180, ftol=1e-9)
    )
    assert res.success, res.message
    return res.x.reshape(size)


def query(parts, ix, anchors, y, weights, exact):
    ms = np.concatenate([np.broadcast_to(ix[:, None, None], (len(ix), 4, 1)), anchors], axis=2).reshape(-1, 4)
    _, reg, bill = tensors(parts, {4: ms})[4]
    labels = np.zeros(ms.shape, int)
    labels[:, 1:] = y[ms[:, 1:]]
    ev = []
    obs = []
    for c in (0, 1):
        labels[:, 0] = c
        score = (person_y(reg, labels) @ weights) @ bill.transpose(0, 2, 1)
        if exact:
            norm, grad = log_partition(score, True)
            ev.append(score.trace(axis1=1, axis2=2) - norm)
            obs.append(np.log(grad[:, 0, 0]))
        else:
            lik = score.diagonal(axis1=1, axis2=2) - logsumexp(score, axis=2)
            ev.append(lik.sum(1))
            obs.append(lik[:, 0])
    return (ev[1] - ev[0]).reshape(len(ix), 2, 2).mean(2).T, np.stack(obs).reshape(2, len(ix), 4)


def run(tag, ids, y, parts, replica):
    reg, _, _, fees = parts
    _, inv, cnt = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    total = np.log1p(fees.sum(1))
    solo = (cnt[inv] == 1) & np.isfinite(total) & (total > 0)
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as ref:
        t, q = ref["train"], ref["q"]
    assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
    s = t[solo[t]]
    ix = q[solo[q]]
    home = parts[1][:, 0]
    blocks, strata = groups_for_training(s, home, total, np.random.default_rng(983 if replica else 358))
    excluded = None
    if replica:
        with np.load(OUT / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["active"], ix)
            excluded = z["donors"]
    anchors = match(s, ix, home, total, np.random.default_rng(947 if replica else 221), excluded)
    suffix = "_replica" if replica else ""
    path = OUT / f"{tag}{suffix}.npz"
    proto = sha256(REPORT / ("replication_protocol.json" if replica else "protocol.json"))
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[ix])
            np.testing.assert_array_equal(z["donors"], anchors)
            assert z["protocol"].item() == proto
        return
    features = np.column_stack([reg, total])
    model = CatBoostClassifier(
        iterations=380,
        depth=5,
        learning_rate=0.04,
        thread_count=2,
        random_seed=441,
        verbose=False,
        allow_writing_files=False,
    )
    model.fit(features[s], y[s])
    prior = model.predict_proba(features[ix])[:, 1]
    table = tensors(parts, {4: blocks})
    fake = y.copy()
    rng = np.random.default_rng(619 if replica else 774)
    for cell in strata:
        fake[cell] = rng.permutation(y[cell])
    changes = []
    observed = []
    for target in (y, fake):
        one = []
        lik = []
        for exact in (False, True):
            weights = exact_fit(table, target, False) if exact else independent_fit(table, target)
            evidence, obs = query(parts, ix, anchors, y, weights, exact)
            one.append(evidence)
            lik.append(obs)
        changes.append(one)
        observed.append(lik)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        active=ix,
        s=s,
        ids=ids[ix],
        labels=y[s],
        train_sets=blocks,
        donors=anchors,
        donor_labels=y[anchors],
        prior=prior,
        evidence=changes,
        logp=observed,
        protocol=proto,
    )
    tmp.replace(path)
    print(tag, len(s), len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        ids, y = z["ids"], z["y"]
    parts = inputs(ids)
    with threadpool_limits(1):
        for tag in (v for v in sys.argv[1:] if v != "--replica"):
            run(tag, ids, y, parts, "--replica" in sys.argv)
