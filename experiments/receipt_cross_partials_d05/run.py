"""Learn signs of monetary mixed differences on bookings independent of their fitted magnitudes."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import get_rows, teacher, roster, odds
from experiments.independent_booking_partition_d05.assess import assess
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "receipt_cross_partials_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("combined", "first_bank_discovery", "second_bank_discovery")
PAIRS = list(zip(*np.triu_indices(5, 1), strict=True))


def design(v, home, eta, disc, rows):
    base = v[disc]
    cuts = np.stack([np.quantile(col[col > 0], [1 / 3, 2 / 3]) for col in base.T])

    def threshold(x):
        return np.concatenate([(x > 0)[:, :, None], x[:, :, None] > cuts[None]], axis=2).astype(float)

    centered = threshold(v[rows]) - threshold(base).mean(0)
    main = centered.reshape(len(rows), -1)
    planet = (home[rows, None] == np.array(["Earth", "Europa", "Mars"])).astype(float)
    basic = np.column_stack(
        [
            np.ones(len(rows)),
            eta[rows],
            planet,
            main,
            (planet[:, :, None] * main[:, None]).reshape(len(rows), -1),
        ]
    )
    pair = np.column_stack(
        [(centered[:, i, :, None] * centered[:, j, None, :]).reshape(len(rows), 9) for i, j in PAIRS]
    )
    return basic, pair


def fit(x, eta, y, sign=None, *, intercept=True):
    ncol = x.shape[1]
    regularization = np.full(ncol, 7.0)
    if intercept:
        regularization[0] = 2.0
    limits = None
    if sign is not None:
        limits = [(None, None)] * (ncol - len(sign)) + [(0, None) if s >= 0 else (None, 0) for s in sign]

    def loss(beta):
        z = eta + x @ beta
        return np.logaddexp(0, z).sum() - y @ z + 0.5 * (regularization * beta) @ beta, x.T @ (
            expit(z) - y
        ) + regularization * beta

    opt = minimize(
        loss,
        np.zeros(ncol),
        jac=True,
        method="L-BFGS-B",
        bounds=limits,
        options={"maxiter": 450, "ftol": 3e-13},
    )
    assert opt.success, opt.message
    if sign is not None:
        assert np.all(opt.x[-len(sign) :] * sign >= -1e-9)
    return opt.x


def partition(ids, t, active):
    t = t[active[t]]
    g = ids.astype("U4")
    unique = np.unique(g[t])
    left = np.random.default_rng(61121).permutation(unique)[: len(unique) // 2]
    m = np.isin(g[t], left)
    return t[m], t[~m]


def estimate(v, home, eta, y, disc, est, q, seed):
    rows = np.r_[disc, est, q]
    params, pairs = design(v, home, eta, disc, rows)
    complete = np.c_[params, pairs]
    a = np.arange(len(disc))
    b = np.arange(len(disc), len(disc) + len(est))
    end = np.arange(len(a) + len(b), len(rows))
    learn = fit(complete[a], eta[disc], y[disc])[-90:]
    sign = np.where(learn >= 0, 1, -1)
    null = sign.reshape(10, 9).copy()
    rng = np.random.default_rng(seed)
    for row in null:
        rng.shuffle(row)
    np.testing.assert_array_equal(null.sum(1), sign.reshape(10, 9).sum(1))
    base = expit(eta[q] + params[end] @ fit(params[b], eta[est], y[est]))
    ps = []
    for region in (sign, null.ravel(), None):
        coef = fit(complete[b], eta[est], y[est], region)
        ps.append(expit(eta[q] + complete[end] @ coef))
    return base, ps, sign, null.ravel()


def run(tag, ids, y, v, home, scope):
    t, q = get_rows(tag)
    ix = q[scope[q]]
    p, source = teacher(tag, ids, t, q)
    eta = np.full(len(ids), np.nan)
    eta[np.r_[t, q]] = odds(p)
    a, b = partition(ids, t, scope)
    banks = [estimate(v, home, eta, y, s, f, ix, seed) for s, f, seed in ((a, b, 722), (b, a, 755))]
    tmp = OUT / f"{tag}.tmp.npz"
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        ix=ix,
        a=a,
        b=b,
        source=source,
        protocol=sha256(REPORT / "protocol.json"),
        base=[x[0] for x in banks],
        p=[x[1] for x in banks],
        sign=[x[2] for x in banks],
        null=[x[3] for x in banks],
    )
    tmp.replace(OUT / f"{tag}.npz")
    print(tag, len(ix), flush=True)


def read(tag, ids, y, t, q):
    t0, q0 = get_rows(tag)
    np.testing.assert_array_equal(t, t0)
    np.testing.assert_array_equal(q, q0)
    p, source = teacher(tag, ids, t, q)
    _, _, scope = roster(ids)
    a, b = partition(ids, t, scope)
    ix = q[scope[q]]
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("a", a),
            ("b", b),
            ("source", source),
            ("ix", ix),
        ):
            np.testing.assert_array_equal(z[k], v)
        assert (
            not np.isin(ids[a].astype("U4"), ids[b].astype("U4")).any()
            and not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
        )
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        np.testing.assert_array_equal(z["sign"].reshape(2, 10, 9).sum(2), z["null"].reshape(2, 10, 9).sum(2))
        base, new = z["base"], z["p"][:, :2]
    old = np.broadcast_to(p[len(t) :], (3, len(q))).copy()
    heads = np.broadcast_to(old[:, None], (3, 2, len(q))).copy()
    old[:, scope[q]] = np.concatenate([expit(odds(base).mean(0))[None], base])
    heads[:, :, scope[q]] = np.concatenate([expit(odds(new).mean(0))[None], new])
    return old, heads


def report():
    import json
    from sklearn.metrics import log_loss

    ids, y, *_ = load_booking_conformity()
    result = assess(OUT, REPORT, read, METHODS, "rank_first_receipt_cross_partials")
    all_p = []
    labels = []
    agree = []
    for k in range(5):
        with np.load(OUT / f"fold{k}.npz") as z:
            ps = np.concatenate([z["base"][:, None], z["p"]], axis=1)
            all_p.append(expit(odds(ps).mean(0)))
            labels.extend(y[z["ix"]])
            agree.extend(z["sign"][0] == z["sign"][1])
    preds = np.concatenate(all_p, axis=1)
    result["paid_native_loss"] = {
        k: float(log_loss(labels, p))
        for k, p in zip(("additive", "discovered", "relocated", "unconstrained"), preds, strict=True)
    }
    result["signed_coefficient_agreement"] = float(np.mean(agree))
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ids, y, *_ = load_booking_conformity()
    v, h, s = roster(ids)
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                report()
            else:
                run(tag, ids, y, v, h, s)
