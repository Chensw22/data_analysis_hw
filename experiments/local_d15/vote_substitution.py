"""Evaluate five matched-order substitutes for a missing historical vote on unpaid Earth orders."""

import json

import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import extra_transfer as et, same_vote as sv
from experiments.local_d15 import full_roster as fr

NAMES = ("compact", "budget", "tabicl", "global_pair", "regional")
RULES = ("both", "stable", "margin", "all")
equal = np.testing.assert_array_equal


def panel(eta, stages, inner, shift, votes, target):
    # Rank all rows before selecting this group. Each vote has only two possible effects.
    fold = np.zeros(len(eta), int)
    branches = np.stack(
        [et.decisions(fold, stages, inner, sv.reference(eta, v))[0] >= 0.5 for v in (False, True)]
    )
    p = np.where(shift == 0, stages[-1], expit(logit(stages[-1]) + shift))
    stable = np.all((inner[:, -1] >= 0.5) == (p >= 0.5), axis=0)
    margin = abs(p - 0.5) >= 0.10
    eligible = np.stack([stable & margin, stable, margin, np.ones(len(p), bool)]) & target
    proxy = np.where(votes >= 0.5, branches[1], branches[0])
    assert proxy.shape == votes.shape and votes.shape[1] == len(p)
    return p, eligible, proxy != (p >= 0.5), branches


def held_inputs(x, y, g, ids, cell):
    registered = x.Deck.notna().to_numpy(bool)
    fixed, _ = fr.rn.recover(x, ids)
    pairs = list(zip(*(fr.rn.material(frame, g, cell, registered) for frame in (x, fixed)), strict=True))
    design = np.c_[
        fr.booking3_eval.inputs(x, g)[0],
        x.CabinNumber.to_numpy(),
        x.Side.eq("S").fillna(False).to_numpy(float),
    ]
    for k in range(5):
        tag = f"fold{k}"
        t, q = sv.get_rows(tag)
        assert max(t.max(), q.max()) < len(y) and not np.intersect1d(g[t], g[q]).size
        labels = np.full(len(y), -1)
        labels[t] = y[t]
        eta, raw, tab = sv.layers(tag, ids, labels, t, q)
        teacher = fr.booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
        shift = fr.rn.offsets(pairs, t, q, y[t], teacher)[0][0]
        with np.load(sv.CACHE / f"same_vote_{tag}.npz") as z:
            for name, val in dict(t=t, q=q, ids=ids[q], labels=y[t], raw=raw).items():
                equal(z[name], val)
            votes = np.vstack([z["tree"], tab, raw[:2]])
            yield t, q, eta, z["stages"], z["inner"], shift, votes


def held_out(x, y, g, ids, cell, extra_vote=None):
    rows = []
    for k, (t, q, eta, stages, inner, shift, votes) in enumerate(held_inputs(x, y, g, ids, cell)):
        if extra_vote is not None:
            votes = np.vstack([votes, extra_vote(k, ids, t, q, y[t])])
        p, mask, change, _ = panel(eta, stages, inner, shift, votes, cell[q] == 4)
        rows.append((q, np.full(len(q), k), p >= 0.5, mask, change))
    idx, folds, pred, mask, change = (np.concatenate(a, axis=-1) for a in zip(*rows, strict=True))
    assert len(np.unique(idx)) == len(idx) == 8532
    return folds, pred == y[idx], g[idx], mask, change


def full(x, y, g, ids, cell, extra_vote=None):
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    eta, raw, tab = sv.layers("full", ids, y, t, q)
    tree = sv.confidence_rank.trees(sv.confidence_rank.matrices(ids), g, t, y, q)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), raw)
    target = cell[q] == 4
    assert fr.cv.b.sha256(fr.CACHE) == json.loads((fr.cv.REPORT / "full_roster.json").read_text())["sha256"]
    with np.load(fr.CACHE) as z:
        equal(z["ids"], ids[q])
        equal(z["cell"], cell[q])
        stages = np.stack([z[k] for k in et.STAGES])
        votes = np.vstack([tree, tab, raw[:2]])
        if extra_vote is not None:
            votes = np.vstack([votes, extra_vote(ids[q])])
        p, mask, change, branches = panel(eta, stages, inner, z["shift"], votes, target)
        np.testing.assert_allclose(p[target], z["combined"][target], atol=1e-12, rtol=0)
    names, reference = fr.four_choice.scored()
    equal(names, ids[q])
    actual = (reference >= 0.5) != (p >= 0.5)
    old = sv.binary_vote.official_vote(ids[q])
    replay = np.where(old, branches[1], branches[0])
    equal((actual & target).sum(), 141)
    return mask, change, actual, branches[0] != branches[1], replay != (reference >= 0.5)


def stats(folds, groups, correct, flip, truth, sub):
    delta = flip * np.where(correct, 1, -1)
    by_order = np.bincount(np.unique(groups, return_inverse=True)[1], weights=delta)
    u, n = np.unique(by_order, return_counts=True)
    boot = np.random.default_rng(20261214).multinomial(len(by_order), n / len(by_order), 10000) @ u
    overlap = int((sub & truth).sum())
    union = int((sub | truth).sum())
    return dict(
        fixed=int((delta > 0).sum()),
        harmed=int((delta < 0).sum()),
        net=int(delta.sum()),
        by_fold=np.bincount(folds, weights=delta).astype(int).tolist(),
        interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        test_proxy=int(sub.sum()),
        overlap=overlap,
        jaccard=overlap / union if union else None,
    )


def sensitivity(correct, held, votes, eligible, surrogate, actual):
    # A thought experiment with fixed rates and unknown coupling, never an estimator of leaderboard gain.
    totals = np.zeros(2)
    table = {}
    for lo, hi in [(0, 0), (1, 2), (3, 4), (5, 5)]:
        h = held & (votes >= lo) & (votes <= hi)
        s = eligible & (surrogate >= lo) & (surrogate <= hi)
        good, bad = int((correct & h).sum()), int((~correct & h).sum())
        m = int((actual & s).sum())
        count = int(s.sum())
        if count:
            flips = (good + bad) * m / count
            limits = [flips - 2 * min(flips, bad), 2 * min(flips, good) - flips]
        else:
            limits = [-bad, good]
        totals += limits
        table[f"{lo}-{hi}"] = dict(
            development_right_wrong=[good, bad], test_changes_rows=[m, count], range=limits
        )
    return dict(by_vote_count=table, total_range=totals.tolist())


def run():
    x, y, g, ids = fr.cv.b.load_manifest()
    assert "Transported" not in x
    cell = fr.cv.at.profiles(x, g)[0]
    folds, correct, groups, held, proxies = held_out(x, y, g, ids, cell)
    test, changes, actual, variable, missed = full(x, y, g, ids, cell)
    out = {}
    for key, h, s in zip(RULES, held, test, strict=True):
        matches = {
            k: stats(folds, groups, correct, h & a, s & actual, s & b)
            for k, a, b in zip(NAMES, proxies, changes, strict=True)
        }
        out[key] = dict(
            development_rows=int(h.sum()),
            test_rows=int(s.sum()),
            test_changes=int((s & actual).sum()),
            test_vote_sensitive_changes=int((s & actual & variable).sum()),
            test_replay_gap=int((s & missed).sum()),
            proxies=matches,
            sensitivity=sensitivity(correct, h, proxies.sum(0), s, changes.sum(0), actual),
        )
        print(
            key,
            out[key]["test_changes"],
            [(k, v["net"], v["interval"], round(v["jaccard"], 3)) for k, v in matches.items()],
            out[key]["sensitivity"]["total_range"],
        )
    main = out["both"]["proxies"]
    keep = (
        all(v["interval"][0] > 0 for v in main.values())
        and main["tabicl"]["jaccard"] >= 0.5
        and max(main[k]["jaccard"] for k in NAMES[:2]) >= 0.5
    )
    report = dict(
        protocol="4f3c6546",
        coverage=len(folds),
        missing=len(y) - len(folds),
        bootstrap_orders=10000,
        limits="Reused development labels. Test outcomes unavailable. All development votes are same-fold substitutes. Interval conditional on frozen fits. Sensitivity assumes test selection rates within each vote stratum, with arbitrary selection of correct or incorrect rows. These are not test gains.",
        rules=out,
        retain=keep,
    )
    (fr.cv.REPORT / "vote_substitution.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
