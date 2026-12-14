"""Re-select late rules on order-held teacher residuals without consulting validation labels."""

from collections import Counter
import json
import resource
import numpy as np
from scipy.special import expit, softmax
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    adjacent_selection,
    bill_ratios,
    booking3,
    booking3_eval,
    child_gap,
    extra_transfer,
    food_density,
    mars_destination,
    mars_ratio,
    payer_gap,
    ratio_extension,
    signed_tariff,
    sleep_receipts,
)
from experiments.local_d14.roster_contrasts import REPORT, odds, profiles

SEED = 20270121
ARMS = ("original", "winner", "average", "filtered")
equal = np.testing.assert_array_equal


class Rules:
    """A set of alternatives. Within a rule, any two columns have disjoint support."""

    def __init__(self, bank, fixed=None, *, rows=None, penalty=16):
        self.names = list(bank)
        self.fixed = self.names.index(fixed) if fixed is not None else None
        self.penalty = penalty
        z = np.stack(list(bank.values())).astype(float)
        if z.ndim == 2:
            z = z[:, None, :]
        assert np.isfinite(z).all() and (np.count_nonzero(z, axis=1) <= 1).all()
        keep = np.any(z != 0, axis=(0, 1))
        self.rows = np.flatnonzero(keep) if rows is None else rows[keep]
        self.z = np.ascontiguousarray(z[:, :, keep])

    def fit(self, t, d, w, signs):
        include = np.isin(t, self.rows)
        a = self.z[:, :, np.searchsorted(self.rows, t[include])]
        grad = a @ d[include]
        info = (a * a) @ w[include]
        shrink = self.penalty + info
        cost = np.log1p(info / self.penalty)
        coef = grad / shrink
        score = 0.5 * (grad * coef - cost).sum(1)
        first = int(score.argmax())
        n = len(score)
        post = softmax(np.r_[np.log(n), score])
        random = a @ (d[include, None] * signs[include])
        control = 0.5 * (random**2 / shrink[:, :, None] - cost[:, :, None]).sum(1).max(0)
        wins = int((control < score[first]).sum())
        fixed = first if self.fixed is None else self.fixed
        basis = (coef[:, :, None] * self.z).sum(1)
        raw = basis[first]
        changes = np.vstack([basis[fixed], raw, post[1:] @ basis, raw * (wins >= 190)])
        details = dict(
            picked=self.names[first], null=float(post[0]), accepted=wins >= 190, kept=first == fixed
        )
        return changes, details


def library(x, g):
    cell = profiles(x, g)[0]
    data = bill_ratios.inputs(x, g)
    child, more = child_gap.fields(x, g, cell)
    sleep, extra, _ = sleep_receipts.fields(x, g)
    routes = x.Destination.fillna("?").to_numpy()
    density, names, _ = food_density.design(x, g)
    grid = (0.5, 1.0, 1.5, 2.0)
    outside = {str(k): ratio_extension.outer_peak(data, k) for k in grid}
    outside["average"] = 0.5 * (outside["0.5"] + outside["1.0"])
    near, names_adj = adjacent_selection.library(x, g)
    out = {
        "child": Rules({"age_gap": child, **more}, "age_gap"),
        "mars": Rules(
            {str(i): mars_ratio.fields(data, peak=i / 100000) for i in range(9270, 9451, 30)},
            "9360",
            penalty=8,
        ),
        "personal": Rules({str(k): bill_ratios.design(data, radius=k)[1] for k in grid}, "1.0"),
        "food": Rules(
            {
                f"{k}_{mall}": ratio_extension.food(x, data, radius=k, mall=mall)
                for k in grid
                for mall in (False, True)
            },
            "0.5_False",
        ),
        "outer": Rules(outside, "average"),
        "sleep": Rules(dict(fraction=sleep, **extra), "fraction"),
    }
    for name, (rows, z, j) in near.items():
        out[name] = Rules(dict(zip(names_adj, z, strict=True)), names_adj[j], rows=rows)
    out["route"] = Rules(mars_destination.library(data, routes))
    out["payer_gap"] = Rules({payer_gap.name(i): v for i, v in enumerate(payer_gap.features(x, g)[0])})
    out["food_density"] = Rules(dict(zip(names, density(np.ones(len(g))), strict=True)), "amount_100")
    assert len(out) == 11 and sum(len(z.names) for z in out.values()) == 1461
    return out


def adjustments(x, g, ids, bank, t, labels, teacher, q):
    assert labels.shape == teacher.shape == t.shape and ((teacher > 0) & (teacher < 1)).all()
    assert not np.intersect1d(g[t], g[q]).size and "Transported" not in x
    groups, idx = np.unique(g[t], return_inverse=True)
    flips = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(len(groups), 199))[idx]
    d = labels - teacher
    w = teacher * (1 - teacher)
    masked = np.full(len(g), np.nan)
    masked[t] = labels
    blocks = [("full", t, q, d, w)]
    *_, d_child, w_child = child_gap.refresh(x, masked, g, ids, profiles(x, g)[0], blocks)[0]
    offsets = np.zeros((len(ARMS), len(g)))
    details = {}
    mars = bank["mars"]
    changes, details["mars"] = mars.fit(t, d, w, flips)
    offsets[:, mars.rows] = changes
    mars_train = offsets[:, t]
    for name, group in bank.items():
        if name == "mars":
            continue
        if name == "route":
            # Each variant updates the Mars teacher with its own preceding price effect.
            for i, arm in enumerate(ARMS):
                p = expit(odds(teacher) + mars_train[i])
                shifts, entry = group.fit(t, labels - p, p * (1 - p), flips)
                offsets[i, group.rows] += shifts[i]
                details[name + "_" + arm] = entry
        else:
            u, v = (d_child, w_child) if name == "child" else (d, w)
            changes, details[name] = group.fit(t, u, v, flips)
            offsets[:, group.rows] += changes
    return offsets[:, q], details


def reading(key, x, y, g, ids):
    raw_key = "test" if key == "full" else key
    f, _, s, refs = extra_transfer.source(raw_key, x, y, g, ids)
    idx = np.arange(len(y), len(g)) if key == "full" else np.arange(len(y))
    return idx, f, s[1], s[2], refs.get("ranked")


def evaluate(key, x, y, g, ids, bank):
    idx, f, base, original, ranked = reading(key, x, y, g, ids)
    pred = np.full((len(ARMS), len(g)), np.nan)
    details = []
    for i, (t, q, p) in enumerate(signed_tariff.teachers(key, x, y, g, ids, f)):
        equal(idx[f == i], q)
        if key == "full":
            equal(t, np.arange(len(y)))
        else:
            equal(t, idx[f != i])
        delta, stats = adjustments(x, g, ids, bank, t, y[t], p, q)
        pred[:, q] = expit(odds(base[f == i]) + delta)
        details.append(stats)
    pred = pred[:, idx]
    assert np.isfinite(pred).all()
    np.testing.assert_allclose(original, pred[0], rtol=0, atol=1e-11)
    equal(original >= 0.5, pred[0] >= 0.5)
    out = {"reconstruction_gap": float(np.max(abs(pred[0] - original)))}
    for arm, b in zip(ARMS, pred, strict=True):
        if key == "full":
            out[arm] = {
                "different_from_trappist": int(np.sum((base >= 0.5) != (b >= 0.5))),
                "different_from_original": int(np.sum((original >= 0.5) != (b >= 0.5))),
            }
        else:
            a = booking3_eval.summary(y[idx], g[idx], f, base, b)
            row = out[arm] = {k: a[k] for k in ("fixed", "harmed", "net", "log_gain", "correct", "by_fold")}
            row["net_to_original"] = int(a["correct"] - np.sum((original >= 0.5) == y))
    if key != "full":
        print(key, [(k, out[k]["net"], out[k]["log_gain"], out[k]["correct"]) for k in ARMS], flush=True)
    else:
        print("full", out, flush=True)
        out["selection"] = details[0]
    return out, dict(ranked=ranked, trappist=base, **dict(zip(ARMS, pred, strict=True))), details


def joint(g, y, predictions):
    groups, code = np.unique(g[: len(y)], return_inverse=True)
    out = {}
    for src, dst in (
        [("ranked", "original")] + [("trappist", a) for a in ARMS] + [("original", a) for a in ARMS[1:]]
    ):
        gain = np.array([((p[dst] >= 0.5) == y).astype(int) - ((p[src] >= 0.5) == y) for p in predictions])
        scores = np.stack([np.bincount(code, weights=d, minlength=len(groups)) for d in gain])
        sums = scores.sum(0)
        levels, counts = np.unique(sums, return_counts=True)
        rng = np.random.default_rng(SEED)
        sim = (rng.multinomial(len(groups), counts / len(groups), 10000) @ levels) / len(scores)
        repeated = np.maximum((scores > 0).sum(0), (scores < 0).sum(0)) >= 4
        corr = np.corrcoef(scores)
        r = dict(
            mean_net=round(float(sums.sum() / len(scores)), 3),
            joint_interval=np.quantile(sim, [0.025, 0.975]).round(3).tolist(),
            order_correlation=round(float(corr[np.triu_indices(len(scores), 1)].mean()), 4),
            effective_repeats=round(float(len(scores) * scores.var(axis=1).sum() / sums.var()), 3),
            net_sum=int(sums.sum()),
            orders_at_least_four=int(repeated.sum()),
            net_at_least_four=int(sums[repeated].sum()),
            distinct_passengers=int(np.any(gain != 0, axis=0).sum()),
            repeated_passenger_changes=int((gain != 0).sum()),
        )
        out[dst + "_vs_" + src] = r
        print(dst, src, r["mean_net"], r["joint_interval"], r["effective_repeats"], flush=True)
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    bank = library(x, g)
    result = dict(
        protocol="8af5e64c",
        families={k: len(v.names) for k, v in bank.items()},
        seed=SEED,
        limits="Existing labels influenced the preceding stages and candidate definitions. All splits share outcomes. Intervals condition on fixed predictions; sign changes are a robustness screen, not an inferential guarantee.",
        panels={},
    )
    snapshots = []
    fits = []
    for key in (*extra_transfer.KEYS, "full"):
        out, p, details = evaluate(key, x, y, g, ids, bank)
        result["panels"][key] = out
        if key != "full":
            snapshots.append(p)
            fits += details
    result["joint"] = joint(g, y, snapshots)
    result["fold_count"] = len(fits)
    selection = result["selection"] = {}
    for name in fits[0]:
        rules = [d[name] for d in fits]
        counts = Counter(item["picked"] for item in rules)
        family = bank[name if name in bank else "route"]
        selection[name] = dict(
            mode=counts.most_common(1)[0],
            different=len(counts),
            kept=sum(d["kept"] for d in rules) if family.fixed is not None else None,
            accepted=sum(d["accepted"] for d in rules),
            mean_null=round(float(np.mean([d["null"] for d in rules])), 4),
        )
    result["peak_mib"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
    (REPORT / "reselect_late.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
