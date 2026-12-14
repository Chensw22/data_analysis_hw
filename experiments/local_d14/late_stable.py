"""Repeat only the calibration fits inside each outer training set (protocol c0df671)."""

import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3, booking3_eval, late_transfer, submit_replay
from experiments.local_d14.roster_contrasts import CACHE, REPORT, odds, paired, profiles

PANELS = ("new", "macro", "aligned")
THRESHOLD = 4


def refits(x, g, ids, t, labels, q, raw):
    assert labels.shape == t.shape and not np.intersect1d(g[t], g[q]).size
    with threadpool_limits(1):
        votes = np.zeros((2, len(q)), int)
        for opt in (dict(seed=submit_replay.SEED), dict(macro=True)):
            fold = booking3.partition(g[t], len(t), **opt)
            for k in range(3):
                use = fold != k
                assert not np.intersect1d(g[t[use]], g[t[~use]]).size
                stages = submit_replay.predict(x, g, ids, t[use], labels[use], q, raw)
                prior = stages["trappist"]
                final = late_transfer.change(prior, stages["food_density"], prior)
                votes[0] += (prior >= 0.5) & (final < 0.5)
                votes[1] += (prior < 0.5) & (final >= 0.5)
        assert (votes.sum(0) <= 6).all()
        return votes


def kept(before, after, votes):
    p = late_transfer.change(before, after, before)
    changed = (before >= 0.5) != (p >= 0.5)
    support = np.where(p >= 0.5, votes[1], votes[0])
    return changed, support


def evaluate(pool, key, x, y, g, ids, original):
    n = len(y)
    fold, after, refs = late_transfer.inputs(key, ids, g, n)
    if key == "aligned":
        with np.load(CACHE / "aligned.npz") as z:
            raw = [z[k][:n] for k in ("global_pair", "regional", "ranked")]
    else:
        opts = dict(macro=True) if key == "macro" else dict(seed=submit_replay.SEED)
        raw = booking3_eval.predictions(x, y, g, ids, profiles(x, g)[0], **opts)[:3]
    np.testing.assert_allclose(raw[0], refs["global_pair"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(raw[1], refs["regional"], rtol=0, atol=1e-12)
    tasks = []
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        work = pool.submit(refits, x, g, ids, t, y[t], q, [v[q] for v in raw])
        tasks.append((q, work))
    changed = np.zeros(n, bool)
    counts = np.full(n, -1)
    before = refs["before"]
    for q, work in tasks:
        changed[q], counts[q] = kept(before[q], after[q], work.result())
        print(key, len(q), changed[q].sum(), (changed[q] & (counts[q] >= THRESHOLD)).sum(), flush=True)
    assert counts.min() >= 0
    results = {}
    for name, parent in refs.items():
        use = changed & ((parent >= 0.5) == (before >= 0.5))
        selected = use & (counts >= THRESHOLD)
        prior = np.where(use, after, parent)
        pred = np.where(selected, after, parent)
        base = booking3_eval.summary(y, g, fold, parent, prior)
        for k, v in base.items():
            assert original[name][k] == v, (key, name, k)
        r = booking3_eval.summary(y, g, fold, parent, pred)
        r["blocks128"] = paired((g - 1) // 128, y, parent, odds(pred) - odds(parent))["interval"]
        r["dropped"] = {k: base[k] - r[k] for k in ("fixed", "harmed", "net")}
        results[name] = r
    return results


def full(x, y, g, ids, expected):
    n = len(y)
    q = np.arange(n, len(ids))
    parent = late_transfer.official(ids[q])
    with np.load(CACHE / "aligned.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        raw = [z[k][q] for k in ("global_pair", "regional", "ranked")]
    t = np.arange(n)
    stages = submit_replay.predict(x, g, ids, t, y, q, raw)
    before = stages["trappist"]
    after = stages["food_density"]
    votes = refits(x, g, ids, t, y, q, raw)
    changed, counts = kept(before, after, votes)
    use = changed & ((parent >= 0.5) == (before >= 0.5))
    assert np.bincount(counts[use], minlength=7).tolist() == expected["repeat_count_histogram"]
    selected = use & (counts >= THRESHOLD)
    pred = np.where(selected, after, parent)
    np.savez_compressed(
        CACHE / "late_stable.npz",
        ids=ids[q],
        parent=parent,
        before=before,
        after=after,
        votes=votes,
        pred=pred,
    )
    return dict(
        changed=int(selected.sum()),
        up=int((selected & (pred >= 0.5)).sum()),
        histogram=np.bincount(counts[use], minlength=7).tolist(),
    )


def run():
    x, y, g, ids = booking3.load_manifest()
    original = json.loads((REPORT / "late_transfer.json").read_text())
    report = dict(
        protocol="c0df671",
        threshold=THRESHOLD,
        limits="The proxy models share training outcomes and components. These counts describe the selected rule, not an independent test of accuracy. Only the postprocessing was retrained in the six inner splits.",
    )
    with ProcessPoolExecutor(max_workers=2) as pool:
        panels = {k: evaluate(pool, k, x, y, g, ids, original["panels"][k]) for k in PANELS}
    report["panels"] = panels
    rows = [v for p in panels.values() for k, v in p.items() if k != "before"]

    def precision(rows):
        return sum(v["fixed"] for v in rows) / sum(v["fixed"] + v["harmed"] for v in rows)

    report["proxy_summary"] = dict(
        lowest_net=min(r["net"] for r in rows),
        kept_precision=precision(rows),
        dropped_precision=precision([r["dropped"] for r in rows]),
    )
    print(report["proxy_summary"], flush=True)
    report["test"] = full(x, y, g, ids, original["test"])
    print(report["test"], flush=True)
    (REPORT / "late_stable.json").write_text(json.dumps(report, indent=2) + "\n")


def export():
    """Freeze only the preferred rule. This function makes no network request."""
    from experiments.local_d14.roster_contrasts import ROOT, sha256
    from online_iteration_d11 import freeze

    path = CACHE / "late_stable.npz"
    report = REPORT / "late_stable.json"
    data = json.loads(report.read_text())
    summary = data["proxy_summary"]
    with np.load(path) as z:
        ids, parent, before, after, votes = [z[k] for k in ("ids", "parent", "before", "after", "votes")]
        np.testing.assert_array_equal(late_transfer.official(ids), parent)
        changed, counts = kept(before, after, votes)
        use = changed & ((parent >= 0.5) == (before >= 0.5))
        select = use & (counts >= THRESHOLD)
        pred = np.where(select, after, parent)
        np.testing.assert_array_equal(pred, z["pred"])
        assert select.sum() == data["test"]["changed"]
    assert summary["lowest_net"] > 0 and summary["kept_precision"] > summary["dropped_precision"]
    packet = dict(
        ids=ids,
        parent=parent,
        old=parent,
        new=pred,
        weight=1.0,
        recipe="increment",
        before=before,
        after=after,
        votes=votes,
    )
    evidence = dict(
        reference="59789584",
        method="Require a decision change with increased within-batch confidence rank between local trappist and food_density. Accept only when the original decision matches 59789584 and at least four of six booking-held calibration refits agree on the change. No labels inferred from competition feedback.",
        protocol=data["protocol"],
        exploratory=True,
        limits=data["limits"],
        proxy_summary=summary,
        test=data["test"],
        sources={
            str(p.relative_to(ROOT)): sha256(p)
            for p in (path, report, REPORT / "late_transfer.json", REPORT / "submit_replay.json")
        },
    )
    return freeze("late_stable", packet, evidence, batch="d14")


def scored():
    """Reconstruct the 59849904 test probabilities. No surrogate scores for training passengers."""
    from online_iteration_d11 import replay
    from scored_context_incumbent import verified_packet

    path, official = verified_packet(
        "proposal_d14_late_stable", "prediction_packet.npz", "59849904", "0.83843"
    )
    with np.load(path) as z:
        ids = z["ids"]
        parent = late_transfer.official(ids)
        np.testing.assert_array_equal(z["parent"], parent)
        before, after = z["before"], z["after"]
        changed, counts = kept(before, after, z["votes"])
        selected = changed & ((parent >= 0.5) == (before >= 0.5)) & (counts >= THRESHOLD)
        expected = np.where(selected, after, parent)
        p = replay(z)
    np.testing.assert_allclose(p, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(ids, official.PassengerId)
    np.testing.assert_array_equal(p >= 0.5, official.Transported)
    assert selected.sum() == 24 and np.sum(selected & (p >= 0.5)) == 11
    return ids, p


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
