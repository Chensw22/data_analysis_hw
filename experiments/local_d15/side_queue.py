"""Do earlier cabin assignments predict port or starboard? No transport labels."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15.booking_gaps import jf, rn, cv

PROTOCOL = "c1ab7a0f"
BORDERS = np.array([0, 1, 4, 16, 64])
SEED = 20270310


def orders():
    x, g, ids = jf.roster()
    z, exact = rn.recover(x, ids)
    assert "Transported" not in z and exact.sum() == 234
    train = pd.read_csv(jf.ROOT / "data/official/train.csv", usecols=["PassengerId"])
    cv.equal(train.PassengerId.to_numpy(), ids[: len(train)])
    tab = pd.DataFrame(
        dict(
            group=g,
            train=np.arange(len(ids)) < len(train),
            side=z.Side,
            G=z.Deck.eq("G").fillna(False).astype(int),
            F=z.Deck.eq("F").fillna(False).astype(int),
        )
    )
    groups = tab.groupby("group")
    assert (groups.train.nunique() == 1).all() and (groups.side.nunique() <= 1).all()
    data = groups.agg(dict(side="first", train="first", G="sum", F="sum")).dropna(subset=["side"])
    assert len(data) == 9262 and (data.G > 0).sum() == 3005
    return (
        data.index.to_numpy(),
        data.train.to_numpy(),
        data.side.eq("S").to_numpy(float),
        data.G.to_numpy(),
        data.F.to_numpy(),
    )


def queue(sign):
    s = np.r_[0.0, np.cumsum(sign)]
    u = np.maximum(0, np.arange(len(sign))[:, None] - BORDERS)
    return -np.diff(s[u], axis=1) / np.sqrt(np.diff(BORDERS))


def evaluate(z, y, train):
    design = np.c_[np.ones(len(y)), z]
    out = []
    penalty = np.diag([0.0, 4.0, 4.0, 4.0, 4.0])
    for bank in [train, ~train]:
        mat, target = design[bank], y[bank]
        alpha = logit(target.mean())
        beta = np.r_[alpha, np.zeros(4)]
        for _ in range(30):
            p = expit(mat @ beta)
            grad = mat.T @ (p - target) + penalty @ beta
            if np.max(np.abs(grad)) < 1e-7:
                break
            hessian = (mat.T * (p * (1 - p))) @ mat + penalty
            beta -= np.linalg.solve(hessian, grad)
        assert np.max(np.abs(grad)) < 1e-7
        query = y[~bank]
        score = design[~bank] @ beta
        gain = (
            query @ (score - alpha) + np.logaddexp(0.0, alpha) * len(query) - np.logaddexp(0.0, score).sum()
        )
        out.append(
            dict(
                n=len(query),
                net=int(((score >= 0) == query).sum() - ((alpha >= 0) == query).sum()),
                log_gain=float(gain),
                coefficients=beta.tolist(),
            )
        )
    return out


def primary(y, train):
    return evaluate(queue(2 * y - 1), y, train)


def run():
    g, train, y, G, F = orders()
    j = G > 0
    i = F > 0
    flag = y[j]
    bank = train[j]
    result = dict(
        G=primary(flag, bank),
        all_to_G=evaluate(queue(2 * y - 1)[j], flag, bank),
        passengers=evaluate(queue((2 * flag - 1) * G[j]), flag, bank),
        F=primary(y[i], train[i]),
    )
    obs = sum(row["log_gain"] for row in result["G"])
    block = 2 * ((g[j] - 1) // 256) + bank
    keys = [np.flatnonzero(block == k) for k in np.unique(block)]
    rng = np.random.default_rng(SEED)
    null = []
    for _ in range(999):
        perm = flag.copy()
        for t in keys:
            perm[t] = rng.permutation(flag[t])
        cv.equal(np.bincount(block, weights=perm), np.bincount(block, weights=flag))
        null.append(sum(row["log_gain"] for row in primary(perm, bank)))
    tail = (1 + int((np.asarray(null) >= obs - 1e-10).sum())) / 1000.0
    passed = tail <= 0.05 and min(v["log_gain"] for v in result["G"]) > 0
    report = dict(
        protocol=PROTOCOL,
        seed=SEED,
        order=["train_to_test", "test_to_train"],
        borders=BORDERS.tolist(),
        scores=result,
        permutation=dict(
            draws=len(null),
            strata=len(keys),
            total=obs,
            tail=tail,
            quantiles=np.quantile(null, [0.025, 0.5, 0.975]).tolist(),
        ),
        advance=bool(passed),
        limits="Public registration fields only. Both directions use previous observed side assignments in pooled booking order, never the current or future order as input. This is an auxiliary task.",
    )
    for key, rows in result.items():
        print(key, [(v["n"], v["net"], round(v["log_gain"], 4)) for v in rows])
    print(report["permutation"], passed)
    (cv.REPORT / "side_queue.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
