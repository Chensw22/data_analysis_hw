"""Estimate whether paired service amounts have asymmetric tails at fixed marginal laws and concordance."""

from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from scipy.stats import kendalltau
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.global_bill_assignment_d05.run import FEES
from experiments.global_bill_assignment_d05.coverage import remaining
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "asymmetric_receipt_tails_d05"
REPORT = ROOT / "reports" / OUT.name
BINS = 6
PAIRS = list(combinations(range(5), 2))


def data(ids):
    frames = [
        pd.read_csv(
            ROOT / f"data/official/{s}.csv",
            usecols=["PassengerId", "Age", "HomePlanet", "Cabin", "CryoSleep", "VIP", "Destination", *FEES],
        )
        for s in ("train", "test")
    ]
    f = pd.concat(frames, ignore_index=True)
    np.testing.assert_array_equal(ids, f.PassengerId)
    bills = f[FEES].to_numpy(float)
    group = f.PassengerId.str[:4]
    room = f.Cabin.str.split("/", expand=True)
    categories = f[["HomePlanet", "CryoSleep", "VIP", "Destination"]].assign(deck=room[0], side=room[2])
    x = np.c_[
        pd.get_dummies(categories.astype("string").fillna("?"), dtype=float),
        f.Age,
        pd.to_numeric(room[1]),
        group.map(group.value_counts()),
        bills > 0,
        np.isnan(bills),
    ]
    return x, bills, group.to_numpy(str), f.HomePlanet.fillna("?").to_numpy(str)


def clayton(u, v, param):
    u, v = np.broadcast_arrays(u, v)
    if param < 1e-6:
        return u * v
    result = np.zeros(u.shape)
    pos = (u > 0) & (v > 0)
    total = np.expm1(-param * np.log(u[pos])) + np.expm1(-param * np.log(v[pos]))
    result[pos] = np.exp(-np.log1p(total) / param)
    return result


def masses(pa, pb, tau):
    u = np.r_[0, np.cumsum(pa)].clip(0, 1)[:, None]
    v = np.r_[0, np.cumsum(pb)].clip(0, 1)[None, :]
    theta = 2 * abs(tau) / (1 - abs(tau))
    result = []
    # Use the same concordance for both mirrors. Reflect the second coordinate for inverse dependence.
    for upper in (False, True):
        z = v if tau >= 0 else 1 - v
        c = (u + z - 1 + clayton(1 - u, 1 - z, theta)) if upper else clayton(u, z, theta)
        c = c if tau >= 0 else u - c
        mass = np.diff(np.diff(c, axis=0), axis=1)
        assert mass.min() > -1e-10
        mass = mass.clip(1e-16)
        np.testing.assert_allclose(mass.sum(0), pb, atol=1e-10)
        np.testing.assert_allclose(mass.sum(1), pa, atol=1e-10)
        result.append(mass)
    return result


def concordance(pair):
    if len(pair) < 5 or (np.ptp(pair, axis=0) == 0).any():
        return 0.0
    return float(kendalltau(pair[:, 0], pair[:, 1]).statistic)


def mixture_weight(lower, upper):
    if not len(lower):
        return 0.5

    def nll(w):
        return -np.log((1 - w) * lower + w * upper).sum() - 4 * np.log(w * (1 - w))

    fit = minimize_scalar(nll, bounds=(1e-5, 1 - 1e-5), method="bounded", options={"xatol": 1e-9})
    assert fit.success
    return fit.x


def tree_ratio(edge):
    m = edge.shape[-1]
    lap = -edge.copy()
    j = np.arange(m)
    lap[:, j, j] = edge.sum(axis=2)
    sign, logdet = np.linalg.slogdet(lap[:, :-1, :-1])
    assert np.all(sign == 1)
    return logdet - (m - 2) * np.log(m)


def class_law(code, amount, home, fit, cal, q):
    active = code >= 0
    pattern = active @ (1 << np.arange(5))
    out = np.zeros((4, len(q)))  # Independent, symmetric tails, fitted asymmetry, shuffled calibration.
    for place in np.unique(home[q]):
        loc = fit[home[fit] == place]
        adjust = cal[home[cal] == place]
        marg = []
        for col in range(5):
            all_codes = code[fit, col]
            local_codes = code[loc, col]
            base = np.bincount(all_codes[all_codes >= 0], minlength=BINS) + 1.0
            count = np.bincount(local_codes[local_codes >= 0], minlength=BINS)
            marg.append((count + 32 * base / base.sum()) / (count.sum() + 32))
        lifts = {}
        for i, j in PAIRS:

            def coactive(rows):
                return rows[active[rows, i] & active[rows, j]]

            allpos, positive, held = map(coactive, (fit, loc, adjust))
            coarse = concordance(amount[allpos][:, [i, j]])
            local = concordance(amount[positive][:, [i, j]])
            tau = np.clip((len(positive) * local + 48 * coarse) / (len(positive) + 48), -0.75, 0.75)
            low, up = masses(marg[i], marg[j], tau)
            a, b = code[held, i], code[held, j]
            w = mixture_weight(low[a, b], up[a, b])
            displaced = np.random.default_rng(441 + 7 * i + j).permutation(b)
            null = mixture_weight(low[a, displaced], up[a, displaced])
            lifts[i, j] = np.stack(
                [((1 - v) * low + v * up) / np.outer(marg[i], marg[j]) for v in (0.5, w, null)]
            )
        for key in np.unique(pattern[q[home[q] == place]]):
            ix = np.flatnonzero((pattern[q] == key) & (home[q] == place))
            selected = q[ix]
            cols = np.flatnonzero((key & (1 << np.arange(5))) > 0)
            base = sum((np.log(marg[c][code[selected, c]]) for c in cols), np.zeros(len(ix)))
            out[:, ix] = base
            if len(cols) < 2:
                continue
            edge = np.zeros((3, len(ix), len(cols), len(cols)))
            for a, b in combinations(range(len(cols)), 2):
                i, j = cols[[a, b]]
                e = lifts[i, j][:, code[selected, i], code[selected, j]]
                edge[:, :, a, b] = edge[:, :, b, a] = e
            for arm, v in enumerate(edge, 1):
                out[arm, ix] += tree_ratio(v)
    return out


def forecast(tag, ids, y, t, q, payload):
    x, bills, group, home = payload
    assert not np.isin(group[t], group[q]).any()
    path = OUT / f"{tag}.npz"
    if not path.exists():
        prior = HistGradientBoostingClassifier(
            max_iter=180,
            max_leaf_nodes=15,
            learning_rate=0.055,
            l2_regularization=4,
            min_samples_leaf=25,
            early_stopping=False,
            random_state=441,
        )
        prior.fit(x[t], y[t])
        baseline = logit(prior.predict_proba(x[q])[:, 1])
        code = np.full(bills.shape, -1, int)
        for j, v in enumerate(bills.T):
            cuts = np.quantile(v[t][v[t] > 0], np.arange(1, BINS) / BINS)
            active = v > 0
            code[active, j] = np.searchsorted(cuts, v[active], side="right")
        scores = []
        for a, b in GroupKFold(2, shuffle=True, random_state=441).split(t, groups=group[t]):
            fit, cal = t[a], t[b]
            assert not np.isin(group[fit], group[cal]).any()
            laws = [class_law(code, bills, home, fit[y[fit] == v], cal[y[cal] == v], q) for v in (0, 1)]
            scores.append(baseline + laws[1] - laws[0])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, ids=ids[q], q=q, training=ids[t], labels=y[t], p=expit(np.mean(scores, axis=0))
        )
        tmp.replace(path)
    with np.load(path) as z:
        for key, val in (("ids", ids[q]), ("q", q), ("training", ids[t]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        pred = z["p"]
    assert pred.shape == (4, len(q)) and np.isfinite(pred).all()
    return pred


def main():
    ids, y, best, known, later = load_booking_conformity()
    previous, held, old, unresolved = remaining()
    np.testing.assert_array_equal(ids[: len(y)][known], held)
    assert previous["remaining"] == 361
    payload = data(ids)
    n = len(y)
    active = (payload[1] > 0).sum(1) >= 2
    report = dict(
        reference=59376537,
        folds={},
        method="Fit class- and home-specific marginal laws for six training-quantile bins per positive service. For each co-active pair fit two mirrored Clayton copulas that share latent Kendall concordance and discrete margins. Reflect one coordinate for negative association. The fitted mixtures can differ in concordance. Estimate the upper versus lower tail weight on separate calibration bookings. Controls use symmetric tails and randomly reassign second-service amounts within calibration class and home. Average the coherent pair-density products over all spanning trees on each passenger's active services. Average both fit/calibration role assignments on log odds. Use the same registration and service occurrence prior in all arms.",
        gate="Require positive accuracy gain over the scored parent and shuffled calibration, positive native gain versus symmetric dependence, and a nonnegative later fold or three improving folds.",
    )
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as design:
        np.testing.assert_array_equal(design["ids"], ids)
        fold, res = design["folds"][0, :n], design["reserved"][:n]
    oof = np.full((6, n), np.nan)
    for k in (4, 0, 1, 2, 3, "full"):
        full = k == "full"
        t = np.arange(n) if full else np.flatnonzero(~res & (fold != k))
        q = np.arange(n, len(ids)) if full else np.flatnonzero(known & (fold == k))
        ind, sym, real, null = forecast("full" if full else f"fold{k}", ids, y, t, q, payload)
        updated = replay(best[q], sym, real, 0.25, 1e-7)
        if full:
            report["test_changes"] = int(((updated >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                sym,
                real,
                updated,
                report,
                version="rank_first_asymmetric_receipt_tails",
                weight=0.25,
            )
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            return
        oof[:, q] = [updated, replay(best[q], sym, null, 0.25, 1e-7), ind, sym, real, null]
        report["folds"][k] = comparison(y[q], best[q], updated)
        if k == 3:
            np.testing.assert_array_equal(known, np.isfinite(oof[0]))
            m = known & active[:n]
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["control"] = comparison(y[known], oof[1, known], oof[0, known])
            report["native"] = comparison(y[m], oof[3, m], oof[4, m])
            report["native_independent"] = comparison(y[m], oof[2, m], oof[4, m])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            miss = old != y[known]
            use = unresolved & active[:n][known]
            for name, rs in (("any", oof[2:, known]), ("asymmetric", oof[4, known][None, :])):
                objection = np.any((rs >= 0.5) != old, axis=0)
                report[name] = dict(
                    fixed=int((miss & use & objection).sum()),
                    harmed=int((~miss & use & objection).sum()),
                    eligible_misses=int((use & miss).sum()),
                )
            gains = [report[j]["net"] for j in ("all", "control", "native")]
            ok = min(gains) > 0 and (
                report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(report["status"], gains, report["asymmetric"], flush=True)
            if not ok:
                return


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
