"""Compare extra corrections on top of the fixed 59849904 policy, using matched booking folds."""

import json
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3, booking3_eval, late_stable, late_transfer, submit_replay
from experiments.local_d14.roster_contrasts import ART, CACHE, REPORT, odds, paired, profiles, sha256

KEYS = (*late_stable.PANELS, "third", "repeat", "block")
STAGES = ("payer_age", "trappist", "food_density")
ROOT = CACHE / "refits_d858769"


def calibrate(x, g, ids, t, labels, q, raw):
    """Outer base stays fixed. Each recalibration sees only a subset of outer training labels."""
    with threadpool_limits(1):
        predictions = []
        for opt in (dict(seed=submit_replay.SEED), dict(macro=True)):
            fold = booking3.partition(g[t], len(t), **opt)
            for k in range(3):
                use = fold != k
                assert not np.intersect1d(g[t[use]], g[t[~use]]).size
                p = submit_replay.predict(x, g, ids, t[use], labels[use], q, raw)
                predictions.append([p[key] for key in STAGES])
        return np.array(predictions)


def source(key, x, y, g, ids):
    n = len(y)
    if key == "test":
        with np.load(CACHE / "aligned.npz") as z, np.load(CACHE / "payer_age.npz") as r:
            for a in (z, r):
                np.testing.assert_array_equal(a["ids"], ids)
            raw = [z[k][n:] for k in ("global_pair", "regional", "ranked")]
            age = r["aligned"][n:]
        with np.load(CACHE / "late_stable.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            return (
                np.zeros(len(ids) - n, int),
                raw,
                np.array([age, z["before"], z["after"]]),
                {"official": z["parent"]},
            )
    fold, after, refs = late_transfer.inputs(key, ids, g, n)
    if key == "aligned":
        with np.load(CACHE / "aligned.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids)
            raw = [z[k][:n] for k in ("global_pair", "regional", "ranked")]
    else:
        opts = dict(
            new=dict(seed=submit_replay.SEED),
            third={},
            repeat=dict(repeat=True),
            macro=dict(macro=True),
            block=dict(blocked=True),
        )
        raw = booking3_eval.predictions(x, y, g, ids, profiles(x, g)[0], **opts[key])[:3]
    np.testing.assert_allclose(raw[0], refs["global_pair"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(raw[1], refs["regional"], atol=1e-12, rtol=0)
    before = refs.pop("before")
    return fold, raw, np.array([refs["payer_age"], before, after]), refs


def refits(pool, key, x, y, g, ids, fold, raw):
    path = ROOT / (key + ".npz")
    query_ids = ids[len(y) :] if key == "test" else ids[: len(y)]
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], query_ids)
            np.testing.assert_array_equal(z["fold"], fold)
            return z["pred"]
    pred = np.full((6, 3, len(fold)), np.nan)
    jobs = []
    for k in np.unique(fold):
        q = np.flatnonzero(fold == k)
        t = np.arange(len(y)) if key == "test" else np.flatnonzero(fold != k)
        actual = q + len(y) if key == "test" else q
        assert not np.intersect1d(g[t], g[actual]).size
        jobs.append((q, pool.submit(calibrate, x, g, ids, t, y[t], actual, [v[q] for v in raw])))
    for q, job in jobs:
        pred[:, :, q] = job.result()
        print(key, len(q), "recalibrated", flush=True)
    assert np.all((pred > 0) & (pred < 1))
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=query_ids, fold=fold, pred=pred)
    temp.replace(path)
    return pred


def decisions(fold, stages, inner, parent):
    """All arrays are aligned to this batch, including the full-data test case."""
    final = stages[-1]
    pairs = np.concatenate([stages[None], inner])
    outcomes = {}
    # positive direction 1, negative direction -1, otherwise no vote
    for name, first, last, ranked in (("best", 1, 2, True), ("relaxed", 1, 2, False), ("early", 0, 1, True)):
        src, dst = pairs[:, first], pairs[:, last]
        direction = (dst >= 0.5).astype(int) - (src >= 0.5).astype(int)
        if ranked:
            for k in np.unique(fold):
                q = fold == k
                active = rankdata(abs(dst[:, q] - 0.5), axis=1) > rankdata(abs(src[:, q] - 0.5), axis=1)
                direction[:, q] *= active
        if name == "early":
            direction *= (dst >= 0.5) == (pairs[:, 2] >= 0.5)
        full = direction[0]
        same = (parent >= 0.5) == (src[0] >= 0.5)
        valid = (full != 0) & same
        support = (direction[1:] == full) & valid
        count = support.sum(axis=0)
        accepted = count >= 4
        if name == "best":
            best = np.where(accepted, final, parent)
            locked = accepted
        else:
            accepted &= ~locked
            both = (support[:3].sum(0) >= 2) & (support[3:].sum(0) >= 2)
            outcomes[name] = dict(
                main=np.where(accepted, final, best),
                both=np.where(accepted & both, final, best),
                unanimous=np.where(accepted & (count == 6), final, best),
            )
    assert not np.any(
        ((outcomes["relaxed"]["main"] >= 0.5) != (best >= 0.5))
        & ((outcomes["early"]["main"] >= 0.5) != (best >= 0.5))
    )
    return best, outcomes


def confidence(fold, best):
    rank = np.zeros(len(fold))
    for k in np.unique(fold):
        use = fold == k
        rank[use] = rankdata(abs(best[use] - 0.5)) / use.sum()
    return rank


def bins(fold, best, cell):
    low = confidence(fold, best) <= 0.2
    return 4 * (cell < 4) + 2 * (best < 0.5) + low


def replicate(fold, g, ids):
    # The saved four predictions used identical booking splits but distinct model inputs.
    pred = np.full((4, len(fold)), np.nan)
    for k in range(4):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        with np.load(ART / f"replication_d14/fold{k}.npz") as z:
            for name, expected in dict(t=t, q=q, ids=ids[q]).items():
                np.testing.assert_array_equal(z[name], expected)
            assert not np.intersect1d(g[t], g[q]).size
            pred[:, q] = z["pred"]
    assert np.isfinite(pred).all()
    return dict(
        cat=pred[0], party=pred[1], tabicl=pred[2], limited=pred[3], committee=expit(odds(pred).mean(0))
    )


def overlap(ids, changes):
    policy = json.loads((REPORT.parent / "online_iteration_d14/authorization.json").read_text())
    steps = [*policy["steps"], policy["manual_after_queue"], policy["fourth"]]
    base = late_transfer.official(ids)
    result = []
    for step in steps:
        file = ART / step["proposal"] / "submission.csv"
        assert sha256(file) == step["sha256"]
        labels = pd.read_csv(file)
        np.testing.assert_array_equal(labels.PassengerId, ids)
        result.append(int(np.sum(changes & (labels.Transported.to_numpy() != (base >= 0.5)))))
    return result


def summaries(y, g, fold, best, proposals, cell, test):
    bucket = bins(fold, best, cell)
    out = {}
    for key, variants in proposals.items():
        p = variants["main"]
        row = booking3_eval.summary(y, g, fold, best, p)
        row["blocks128"] = paired((g - 1) // 128, y, best, odds(p) - odds(best))["interval"]
        for k, v in variants.items():
            if k == "main":
                continue
            detail = booking3_eval.summary(y, g, fold, best, v)
            row[k] = [detail[s] for s in ("fixed", "harmed", "net")]
        for label, use in (
            ("up", best < 0.5),
            ("down", best >= 0.5),
            ("down_earth_non_f", (best >= 0.5) & (cell == 1)),
        ):
            flip = use & ((p >= 0.5) != (best >= 0.5))
            row[label] = [int(flip.sum()), int(((p[flip] >= 0.5) == y[flip]).sum())]
        flip = (best >= 0.5) != (p >= 0.5)
        count = np.bincount(bucket[flip], minlength=8)
        gain = np.bincount(
            bucket[flip], weights=2 * ((p[flip] >= 0.5) == y[flip]).astype(int) - 1, minlength=8
        )
        assert gain.sum() == row["net"]
        target = np.array(test[key]["mix"])
        row["median_rank"] = round(float(np.median(confidence(fold, best)[flip])), 4)
        row["weighted"] = round(float(target @ (gain / (count + 4))), 3)
        row["unsupported"] = int(target[count == 0].sum())
        out[key] = row
    return out


def evaluate(key, x, y, g, ids, pool, test=None):
    f, raw, stages, refs = source(key, x, y, g, ids)
    scores = refits(pool, key, x, y, g, ids, f, raw)
    if key == "aligned":
        refs.update(replicate(f, g, ids))
    out = {}
    cell = profiles(x, g)[0]
    for name, base in refs.items():
        best, variants = decisions(f, stages, scores, base)
        if key == "test":
            test_ids, scored = late_stable.scored()
            np.testing.assert_array_equal(test_ids, ids[len(y) :])
            np.testing.assert_allclose(best, scored, atol=1e-12, rtol=0)
            np.testing.assert_array_equal(best >= 0.5, scored >= 0.5)
            for method, trial in variants.items():
                changes = (trial["main"] >= 0.5) != (scored >= 0.5)
                out[method] = dict(
                    changed=int(changes.sum()),
                    median_rank=round(float(np.median(confidence(f, scored)[changes])), 4),
                    mix=np.bincount(bins(f, scored, cell[len(y) :])[changes], minlength=8).tolist(),
                    overlap=overlap(test_ids, changes),
                    down_earth_non_f=int((changes & (scored >= 0.5) & (cell[len(y) :] == 1)).sum()),
                    up=int((changes & (scored < 0.5)).sum()),
                    both=int(np.count_nonzero((trial["both"] >= 0.5) != (scored >= 0.5))),
                    unanimous=int(np.count_nonzero((trial["unanimous"] >= 0.5) != (scored >= 0.5))),
                )
            print(key, out, flush=True)
            return out
        if key in late_stable.PANELS and name in ("ranked", "global_pair", "regional", "payer_age"):
            old = json.loads((REPORT / "late_stable.json").read_text())["panels"][key][name]
            for k, v in booking3_eval.summary(y, g, f, base, best).items():
                assert old[k] == v, (key, name, k)
        out[name] = summaries(y, g, f, best, variants, cell[: len(y)], test)
    for k in ("relaxed", "early"):
        print(key, k, [(n, r[k]["fixed"], r[k]["harmed"], r[k]["net"]) for n, r in out.items()], flush=True)
    return out


def export(method):
    """Rebuild a candidate using only the scored test baseline and predictions for test orders."""
    from online_iteration_d11 import freeze, replay

    path = REPORT / "extra_transfer.json"
    report = json.loads(path.read_text())
    ids, parent = late_stable.scored()
    n = len(ids)
    with (
        np.load(CACHE / "late_stable.npz") as a,
        np.load(CACHE / "payer_age.npz") as b,
        np.load(ROOT / "test.npz") as r,
    ):
        np.testing.assert_array_equal(a["ids"], ids)
        np.testing.assert_array_equal(b["ids"][-n:], ids)
        np.testing.assert_array_equal(r["ids"], ids)
        stages = np.array([b["aligned"][-n:], a["before"], a["after"]])
        inner = r["pred"]
        best, proposals = decisions(np.zeros(n, int), stages, inner, a["parent"])
    np.testing.assert_allclose(parent, best, rtol=0, atol=1e-12)
    trial = proposals[method]["main"]
    change = (parent >= 0.5) != (trial >= 0.5)
    assert change.sum() == report["test"][method]["changed"]
    pred = np.where(change, trial, parent)
    packet = dict(
        ids=ids,
        parent=parent,
        old=parent,
        new=pred,
        weight=1.0,
        recipe="increment",
        stages=stages,
        inner=inner,
        step=method,
    )
    np.testing.assert_array_equal(replay(packet) >= 0.5, pred >= 0.5)
    summary = {
        k: [r["ranked"][method]["net"], r["ranked"][method]["by_fold"], r["ranked"][method]["weighted"]]
        for k, r in report["panels"].items()
    }
    rules = dict(
        relaxed="Require trappist and food_density to disagree in the full fit and at least four of six recalibrations in the same direction, irrespective of their confidence ranks.",
        early="Require a payer_age to trappist decision change with higher confidence rank, confirmed by food_density, in the full fit and at least four of six recalibrations.",
    )
    evidence = dict(
        reference="59849904",
        exploratory=True,
        protocol=report["protocol"],
        method=rules[method] + " Preserve all previous changes. Use only labels from training bookings.",
        limits=report["limits"],
        primary_net_by_fold_weighted=summary,
        test=report["test"][method],
        report_sha256=sha256(path),
    )
    return freeze("extra_" + method, packet, evidence, batch="d14")


def run():
    x, y, g, ids = booking3.load_manifest()
    ROOT.mkdir(exist_ok=True)
    report = dict(
        protocol="d858769",
        supplement="5c7c3a0",
        reference="59849904",
        limits="The 4 proxies overlap and are scored on repeatedly used labels. Report incremental effects after restoring the late_stable rule in each fold. Only the official test set uses the actual public entry. Sensitivity controls give fixed, harmed and net counts. Up and down give total changes and corrections. Earth payers outside F moving down were checked after a preliminary pre-vote review, not used to exclude individual passengers.",
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        report["test"] = evaluate("test", x, y, g, ids, pool)
        report["panels"] = {k: evaluate(k, x, y, g, ids, pool, report["test"]) for k in KEYS}
    (REPORT / "extra_transfer.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
