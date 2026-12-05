"""Calibrate a teacher with feature-dependent lower and upper probability limits."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits
from experiments.lookahead_boost_d05.residual import teacher_offset
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "solo_calibration_limits_d05"
REPORT = ROOT / "reports" / OUT.name


def encode(frame, t):
    blocks = []
    for name in ("HomePlanet", "Destination", "CryoSleep", "Deck", "Side", "VIP"):
        values = frame[name].fillna("?").astype(str).to_numpy()
        cats = np.unique(values[t])
        blocks.append((values[:, None] == cats).astype(float))
    for name in ("Age", "RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"):
        x = frame[name].to_numpy(float)
        if name != "Age":
            x = np.log1p(x)
            blocks.append(((x > 0) & np.isfinite(x))[:, None])
        valid = np.isfinite(x)
        observed = x[t][valid[t]]
        center = np.median(observed)
        scale = max(float(np.std(observed)), 1.0)
        v = np.where(valid, (x - center) / scale, 0.0).clip(-4, 4)
        blocks.append(np.column_stack((~valid, v)))
    m = np.column_stack(blocks)
    return np.column_stack((np.ones(len(frame)), m - m[t].mean(0)))


def values(off, weights, features, theta):
    logits = features @ weights
    mix = softmax(np.column_stack([logits, np.zeros(len(features))]), axis=1)
    clean = expit(theta[0] + theta[1] * off)
    pred = mix[:, 0] + mix[:, 2] * clean
    return pred, mix, clean


def fit(off, y, features, *, fixed=None, initial=None):
    dim = features.shape[1]
    prior = np.zeros((dim, 2))
    prior[0] = np.log(0.05)
    if initial is not None:
        prior[0] = initial
    precision = np.full((dim, 2), 4.0)
    precision[0] = 1.0
    theta_prior = np.array([0.0, 1.0])
    learn = fixed is None
    start = np.r_[prior.ravel(), theta_prior] if learn else prior.ravel()

    def objective(params):
        w = params[: dim * 2].reshape(dim, 2)
        theta = params[-2:] if learn else fixed
        p, mix, clean = values(off, w, features, theta)
        p = np.clip(p, 1e-12, 1 - 1e-12)
        r = (p - y) / (p * (1 - p))
        dw = w - prior
        loss = -np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)) + 0.5 * np.sum(precision * dw**2)
        grad = (
            features.T @ (r[:, None] * mix[:, :2] * np.column_stack([1 - p, -p])) + precision * dw
        ).ravel()
        if learn:
            d = theta - theta_prior
            loss += 2 * d @ d
            v = r * mix[:, 2] * clean * (1 - clean)
            grad = np.r_[grad, np.array([v.sum(), v @ off]) + 4 * d]
        return loss, grad

    bounds = [(-6.0, 6.0)] * len(start)
    if learn:
        bounds[-1] = (0.1, 5.0)
    opt = minimize(
        objective, start, method="L-BFGS-B", jac=True, bounds=bounds, options={"ftol": 1e-11, "maxiter": 350}
    )
    assert opt.success, opt.message
    return opt.x[: 2 * dim].reshape(dim, 2), opt.x[-2:] if learn else fixed


def forecast(tag, frame, ids, y, t, q, size):
    src = ART / "tabicl_support_prevalence_d04" / f"{tag}_teacher.npz"
    offset = teacher_offset(tag, t, q, ids)
    iq = np.flatnonzero(size[q] == 1)
    ix = q[iq]
    solo = np.flatnonzero(size[t] == 1)
    rng = np.random.default_rng(3166)
    parts = np.array_split(rng.permutation(solo), 2)
    native = np.empty((2, 2, len(ix)))
    base = np.empty((2, len(ix)))
    diag = []
    for k, part in enumerate(parts):
        z = encode(frame, t[part])
        off = offset[part]
        ytrain = y[t[part]]
        uni, theta = fit(off, ytrain, np.ones((len(part), 1)))
        base[k] = values(offset[len(t) :][iq], uni, np.ones((len(ix), 1)), theta)[0]
        shuffled = np.arange(len(part))
        for cell in np.array_split(np.argsort(off, kind="stable"), 10):
            shuffled[cell] = rng.permutation(cell)
        limits = []
        for arm, j in enumerate((np.arange(len(part)), shuffled)):
            w, _ = fit(off, ytrain, z[t[part[j]]], fixed=theta, initial=uni[0])
            native[arm, k], mix, _ = values(offset[len(t) :][iq], w, z[ix], theta)
            limits.append(
                np.quantile(np.column_stack([mix[:, 0], 1 - mix[:, 1]]), [0.1, 0.5, 0.9], axis=0).tolist()
            )
        diag.append(dict(rows=len(part), teacher_affine=theta.tolist(), limit_quantiles=limits))
    change = odds(native) - odds(base)
    pooled = expit(odds(base).mean(0))
    head = expit(odds(pooled) + shared_delta(change[:, 0], change[:, 1]))
    dest = OUT / f"{tag}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        ids=ids[ix],
        active=ix,
        q=q,
        t=t,
        labels=y[t],
        pooled=pooled,
        head=head,
        native=native,
        base=base,
        teacher=expit(offset[len(t) :][iq]),
        source=sha256(src),
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    return ix, pooled, head, diag


def main():
    OUT.mkdir(exist_ok=True)
    ids, y, parent, known, later = load_booking_conformity()
    full = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{k}.csv") for k in ("train", "test")], ignore_index=True
    )
    np.testing.assert_array_equal(ids, full.PassengerId)
    full[["Deck", "Side"]] = full.Cabin.str.split("/", expand=True)[[0, 2]]
    _, inv, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    size = n[inv]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    head, held = (np.full((2, len(y)), np.nan) for _ in range(2))
    rep = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={}, fits={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, d = forecast(f"fold{k}", full, ids, y, t, q, size)
        base[ix], head[:, ix] = a, b
        held[:, q] = parent[q]
        held[:, ix] = replay(parent[ix], a, b, 0.25, 1e-7)
        rep["folds"][str(k)] = comparison(y[q], parent[q], held[0, q])
        rep["fits"][str(k)] = d
    assert np.array_equal(np.isfinite(held), np.tile(known, (2, 1)))
    for name, mask in (("overall", known), ("later", later)):
        ix = mask & np.isfinite(base)
        rep[name] = {
            arm: dict(
                transfer=comparison(y[mask], parent[: len(y)][mask], held[i, mask]),
                native_solo=comparison(y[ix], base[ix], head[i, ix]),
            )
            for i, arm in enumerate(("real", "permuted"))
        }
    real, null = [j["transfer"]["net"] for j in rep["overall"].values()]
    native = rep["overall"]["real"]["native_solo"]
    rep["full_fit"] = (
        real > max(0, null)
        and rep["later"]["real"]["transfer"]["net"] >= 0
        and native["after_log_loss"] < native["before_log_loss"]
    )
    if rep["full_fit"]:
        q = np.arange(len(y), len(ids))
        ix, a, b, _ = forecast("full", full, ids, y, np.arange(len(y)), q, size)
        old = parent[q].copy()
        new = old.copy()
        old[ix - len(y)], new[ix - len(y)] = a, b[0]
        pred = replay(parent[q], old, new, 0.25, 1e-7)
        rep.update(test_changes=int(((pred >= 0.5) != (parent[q] >= 0.5)).sum()), eligible_test=len(ix))
        freeze(
            ids[q], parent[q], old, new, pred, rep, version="rank_first_solo_calibration_limits", weight=0.25
        )
    (REPORT / "results.json").write_text(json.dumps(rep, indent=2) + "\n")
    print(real, null, rep["full_fit"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
