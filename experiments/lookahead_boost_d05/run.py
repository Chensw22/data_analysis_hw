"""Compare greedy and globally selected depth-two trees for each Newton boosting step."""

import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from bayesian_manifest_forest_n23 import design
from experiments.bart_receipt_slope_d04.run import data
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.error_coverage_d04.dec5_families import remaining_panel
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "lookahead_boost_d05"
REPORT = ROOT / "reports" / OUT.name
SEEDS = (441, 883, 1621)
PENALTY = 4.0
MIN_LEAF = 18
STEPS = 160


def cut_library(x, train):
    columns = []
    seen = set()
    for j in range(x.shape[1]):
        t = x[train, j]
        observed = np.unique(t)
        if len(observed) < 2:
            continue
        if len(observed) <= 10:
            thresholds = observed[:-1]
        else:
            positive = t[t > 0]
            thresholds = np.unique(
                np.r_[
                    0,
                    np.quantile(t, np.arange(1, 10) / 10),
                    np.quantile(positive, [0.125, 0.375, 0.625, 0.875]) if len(positive) else [],
                ]
            )
        for v in thresholds:
            use = t > v
            if min(use.sum(), (~use).sum()) < MIN_LEAF:
                continue
            key = np.packbits(use).tobytes()
            if key not in seen:
                columns.append(x[:, j] > v)
                seen.add(key)
    return np.asfortranarray(np.column_stack(columns))


def best_children(g, h, count, intersection_g, intersection_h, intersection_count, minimum, penalty):
    gain = g * g / (h + penalty)
    remainder_g = g[:, None] - intersection_g
    remainder_h = np.maximum(h[:, None] - intersection_h, 0)
    split = intersection_g**2 / (intersection_h + penalty) + remainder_g**2 / (remainder_h + penalty)
    valid = (intersection_count >= minimum) & (count[:, None] - intersection_count >= minimum)
    split = np.where(valid, split, -np.inf)
    child = split.argmax(axis=1)
    best = split[np.arange(len(g)), child]
    return np.where(best > gain, child, -1), np.maximum(gain, best)


def choose(x, g, h, lookahead, minimum=MIN_LEAF, penalty=PENALTY):
    # Entry (j,k) sums over observations satisfying both binary predicates.
    n = x.sum(axis=0)
    common = x.T @ x
    gp = g @ x
    hp = h @ x
    gg = x.T @ (g[:, None] * x)
    hh = x.T @ (h[:, None] * x)
    gn = g.sum() - gp
    hn = h.sum() - hp
    t, gt = best_children(gp, hp, n, gg, hh, common, minimum, penalty)
    f, gf = best_children(
        gn,
        hn,
        len(x) - n,
        gp[None, :] - gg,
        np.maximum(hp[None, :] - hh, 0),
        n[None, :] - common,
        minimum,
        penalty,
    )
    value = gt + gf if lookahead else gp**2 / (hp + penalty) + gn**2 / (hn + penalty)
    ok = (n >= minimum) & (len(x) - n >= minimum)
    assert ok.any()
    root = np.where(ok, value, -np.inf).argmax()
    return int(root), int(f[root]), int(t[root]), float(gt[root] + gf[root])


def leaves(x, tree):
    root, left, right = tree[:3]
    a = x[:, left].astype(int) if left >= 0 else 0
    b = x[:, right].astype(int) if right >= 0 else 0
    return np.where(x[:, root], 2 + b, a)


def check_solver():
    rng = np.random.default_rng(441)
    x = rng.random((100, 5)) > 0.5
    g = rng.normal(size=len(x))
    h = rng.uniform(0.1, 0.25, len(x))
    expected = 0.0
    for root in range(x.shape[1]):
        for l in range(-1, x.shape[1]):
            for r in range(-1, x.shape[1]):
                leaf = leaves(x, (root, l, r))
                count = np.bincount(leaf, minlength=4)
                used = count > 0
                if count[used].min() < 3:
                    continue
                gg = np.bincount(leaf, weights=g, minlength=4)
                hh = np.bincount(leaf, weights=h, minlength=4)
                expected = max(expected, (gg**2 / (hh + PENALTY)).sum())
    tree = choose(x.astype(float), g, h, True, minimum=3)
    np.testing.assert_allclose(tree[-1], expected, atol=1e-8)


def fit(cuts, t, q, y, seed, initial=None):
    rng = np.random.default_rng(seed)
    if initial is None:
        initial = np.full(len(t) + len(q), logit((0.5 + y[t].sum()) / (len(t) + 1)))
    assert initial.shape == (len(t) + len(q),) and np.isfinite(initial).all()
    logits = np.stack([initial, initial])
    selected = np.r_[t, q]
    different = 0
    for _ in range(STEPS):
        cols = rng.choice(cuts.shape[1], min(40, cuts.shape[1]), replace=False)
        all_x = cuts[np.ix_(selected, cols)]
        x = np.ascontiguousarray(all_x[: len(t)], dtype=float)
        trees = []
        for arm in (0, 1):
            p = expit(logits[arm, : len(t)])
            g = y[t] - p
            h = p * (1 - p)
            tree = choose(x, g, h, bool(arm))
            trees.append(tree[0])
            leaf = leaves(all_x, tree)
            grad = np.bincount(leaf[: len(t)], weights=g, minlength=4)
            curvature = np.bincount(leaf[: len(t)], weights=h, minlength=4)
            np.testing.assert_allclose(
                (grad**2 / (curvature + PENALTY)).sum(), tree[-1], rtol=1e-9, atol=1e-8
            )
            logits[arm] += 0.08 * (grad / (curvature + PENALTY))[leaf]
        different += trees[0] != trees[1]
    return logits[:, len(t) :], different


def forecast(tag, ids, groups, y, frame, size, t, q):
    assert not set(groups[t]).intersection(groups[q])
    cuts = cut_library(design(frame, t, size), t)
    outputs = []
    for seed in SEEDS:
        path = OUT / f"{tag}_{seed}.npz"
        if not path.exists():
            logits, different = fit(cuts, t, q, y, seed)
            tmp = path.with_suffix(".tmp.npz")
            np.savez_compressed(
                tmp,
                q=q,
                ids=ids[q],
                t=ids[t],
                y=y[t],
                logits=logits,
                different=different,
                columns=cuts.shape[1],
            )
            tmp.replace(path)
        with np.load(path) as z:
            for k, v in (("q", q), ("ids", ids[q]), ("t", ids[t]), ("y", y[t]), ("columns", cuts.shape[1])):
                np.testing.assert_array_equal(z[k], v)
            outputs.append(z["logits"])
    return np.asarray(outputs)


def main():
    check_solver()
    OUT.mkdir(exist_ok=True)
    REPORT.mkdir(exist_ok=True)
    ids, y, best, known, later = load_booking_conformity()
    frame, groups, size, *_ = data(ids)
    panel, held, old_vote, unanimous = remaining_panel()
    np.testing.assert_array_equal(held, ids[: len(y)][known])
    assert panel["remaining"] == 396
    n = len(y)
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        folds, res = z["folds"][0, :n], z["reserved"][:n]
    oof = np.full((3 + len(SEEDS), n), np.nan)
    report = dict(
        reference=59376537,
        folds={},
        seeds=SEEDS,
        method="At each of 160 shrinkage-.08 Newton updates compare every depth-two tree over 40 sampled binary predicates against greedy root selection with optimal children. Both use the same predicate library from training passengers, minimum leaf count 18, leaf penalty four and paired random subspaces. Select a distinct split for each child or stop at that node. Pool logits over three fixed seeds before transferring one quarter of the lookahead-versus-greedy contrast.",
        gate="Require positive pooled native and transferred accuracy, at least two nonnegative individual-seed transfer nets, and a nonnegative later fold or three positive held folds. Count prior unanimous errors independently.",
    )
    for k in (4, 0, 1, 2, 3, "full"):
        t = np.arange(n) if k == "full" else np.flatnonzero(~res & (folds != k))
        q = np.arange(n, len(ids)) if k == "full" else np.flatnonzero(known & (folds == k))
        tag = "full" if k == "full" else f"fold{k}"
        raw = forecast(tag, ids, groups, y, frame, size, t, q)
        base, new = expit(raw.mean(axis=0))
        score = replay(best[q], base, new, 0.25, 1e-7)
        if k == "full":
            report["changed_test"] = int(((score >= 0.5) != (best[q] >= 0.5)).sum())
            freeze(
                ids[q],
                best[q],
                base,
                new,
                score,
                report,
                version="rank_first_two_level_lookahead",
                weight=0.25,
            )
            return
        oof[:, q] = [score, base, new, *[replay(best[q], *expit(pair), 0.25, 1e-7) for pair in raw]]
        report["folds"][k] = comparison(y[q], best[q], score)
        print(tag, report["folds"][k]["net"], flush=True)
        if k == 3:
            np.testing.assert_array_equal(np.isfinite(oof[0]), known)
            report["all"] = comparison(y[known], best[:n][known], oof[0, known])
            report["native"] = comparison(y[known], oof[1, known], oof[2, known])
            report["later"] = comparison(y[later], best[:n][later], oof[0, later])
            report["seed_nets"] = [
                comparison(y[known], best[:n][known], row[known])["net"] for row in oof[3:]
            ]
            wrong = y[known] != old_vote
            assert (unanimous & wrong).sum() == 396
            g, o = [(row[known] >= 0.5) != old_vote for row in oof[1:3]]
            for key, flag in (("either", g | o), ("lookahead_only", o & ~g)):
                report[key] = dict(
                    corrected=int((flag & unanimous & wrong).sum()),
                    harmed=int((flag & unanimous & ~wrong).sum()),
                )
            ok = (
                min(report[key]["net"] for key in ("all", "native")) > 0
                and sum(v >= 0 for v in report["seed_nets"]) >= 2
                and (report["later"]["net"] >= 0 or sum(f["net"] > 0 for f in report["folds"].values()) >= 3)
            )
            report["status"] = "eligible" if ok else "retired"
            (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                report["status"], report["native"]["net"], report["all"]["net"], report["either"], flush=True
            )
            if not ok:
                return


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
