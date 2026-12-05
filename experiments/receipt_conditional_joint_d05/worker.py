"""Reconstruct the joint distribution of budget and service allocation under both conditional update orders."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from experiments.budget_edge_density_d05.worker import rows, ART, CATEGORIES, SETTINGS
from kaggle_workflow import sha256

OUT = ART / "receipt_conditional_joint_d05"
REPORT = ROOT / "reports" / OUT.name
N = 8


def fit(x, y, multi=False):
    model = CatBoostClassifier(
        **(SETTINGS | dict(loss_function="MultiClass" if multi else "Logloss", iterations=300))
    )
    model.fit(x, y, cat_features=[c for c in x if c in CATEGORIES])
    np.testing.assert_array_equal(model.classes_, np.arange(N if multi else 2))
    return model


def tables(model, x, ask):
    data = x.iloc[np.repeat(ask, N)].copy()
    data["OtherBand"] = np.tile(np.arange(N), len(ask))
    result = []
    for c in (0, 1):
        data["CandidateOutcome"] = c
        result.append(model.predict_proba(data, thread_count=2).reshape(-1, N, N))
    return np.stack(result)


def stationary(a, b):
    # A maps allocation to budget and B maps budget to allocation.
    np.testing.assert_allclose(a.sum(-1), 1, atol=1e-12)
    np.testing.assert_allclose(b.sum(-1), 1, atol=1e-12)
    step = a @ b
    p = np.full(step.shape[:-1], 1 / N)
    for k in range(500):
        after = (p[..., None, :] @ step)[..., 0, :]
        err = float(np.max(abs(after - p)))
        p = after
        if err < 1e-12:
            break
    assert err < 1e-12
    t = (p[..., None, :] @ a)[..., 0, :]
    end_t = p[..., None] * a
    end_s = np.swapaxes(t[..., None] * b, -1, -2)
    np.testing.assert_allclose(end_t.sum(-1), end_s.sum(-1), atol=1e-10)
    np.testing.assert_allclose(end_t.sum(-2), end_s.sum(-2), atol=1e-10)
    # Solve balance equations independently at several held design points.
    for block, pi in zip(step.reshape(-1, N, N)[::173], p.reshape(-1, N)[::173]):
        mat = block.T - np.eye(N)
        mat[-1] = 1
        rhs = np.zeros(N)
        rhs[-1] = 1
        np.testing.assert_allclose(np.linalg.solve(mat, rhs), pi, atol=1e-10)
    return end_t, end_s, p, t, k + 1


def run(tag):
    x, y, g, ids, fraction, valid, count = rows(allocation=True)
    total = x.pop("ReceiptTotal").to_numpy()
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    assert not np.intersect1d(g[t], g[q]).size
    s, ix = t[valid[t]], q[valid[q]]
    cuts = np.stack([np.quantile(v[s], np.arange(1, N) / N) for v in (fraction, total)])
    alloc, budget = (np.searchsorted(edge, v, side="right") for edge, v in zip(cuts, (fraction, total)))
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["ids"], ids[ix])
            assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        return
    shuffled = alloc[s].copy()
    rng = np.random.default_rng(761)
    cells = pd.DataFrame(dict(y=y[s], home=x.HomePlanet.to_numpy()[s], used=count[s]))
    for idx in cells.groupby(list(cells), sort=True).indices.values():
        shuffled[idx] = rng.permutation(alloc[s][idx])
    train = x.iloc[s]
    ask = x.iloc[ix]
    p0 = fit(train, y[s]).predict_proba(ask)[:, 1]
    pt = fit(train.assign(BudgetBand=budget[s]), y[s]).predict_proba(ask.assign(BudgetBand=budget[ix]))[:, 1]
    heads = []
    joints = []
    marginals = []
    iters = []
    tv = []
    for a in (alloc[s], shuffled):
        ps = fit(train.assign(AllocationBand=a), y[s]).predict_proba(ask.assign(AllocationBand=alloc[ix]))[
            :, 1
        ]
        pts = fit(train.assign(BudgetBand=budget[s], AllocationBand=a), y[s]).predict_proba(
            ask.assign(BudgetBand=budget[ix], AllocationBand=alloc[ix])
        )[:, 1]
        heads.append([p0, pt, ps, pts])
        cond_a = fit(train.assign(OtherBand=a, CandidateOutcome=y[s]), budget[s], True)
        cond_b = fit(train.assign(OtherBand=budget[s], CandidateOutcome=y[s]), a, True)
        end_t, end_s, sa, sb, n = stationary(tables(cond_a, x, ix), tables(cond_b, x, ix))
        pos = np.arange(len(ix))
        joints.append(np.stack([v[:, pos, alloc[ix], budget[ix]] for v in (end_t, end_s)]))
        marginals.append(np.stack([sa[:, pos, alloc[ix]], sb[:, pos, budget[ix]]]))
        tv.append(0.5 * abs(end_t - end_s).sum((-1, -2)))
        iters.append(n)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        s=s,
        active=ix,
        ids=ids[ix],
        labels=y[s],
        cuts=cuts,
        bins=np.stack([alloc[ix], budget[ix]]),
        train_alloc=[alloc[s], shuffled],
        binary=heads,
        joint=joints,
        marginal=marginals,
        tv=tv,
        iterations=iters,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for tag in sys.argv[1:]:
        run(tag)
