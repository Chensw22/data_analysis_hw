"""Refit two November receipt rules before the five-fold Mitra vote enters the probability model."""

import json
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

import honest_sequential_receipt_density_n28 as seq
import verify_zero_receipt_density_n29 as zero
import verify_coupled_service_families_n29 as joint
from experiments.local_d15 import vote_effects as ve
from experiments.local_d15.vote_effects import fr, ma, sv, et, equal

ROOT = ma.mf.ROOT
NAMES = ("mitra", "sequence", "both", "sequence_median", "both_median")
ARMS = ("keep_vote", "combined")


def designs(ids):
    frame = pd.concat(
        [
            pd.read_csv(
                ROOT / "data/official" / f"{k}.csv", usecols=lambda c: c not in ("Name", "Transported")
            )
            for k in ("train", "test")
        ],
        ignore_index=True,
    )
    equal(frame.PassengerId, ids)
    return (*seq.design(frame), frame.PassengerId.str[:4].to_numpy(), *joint.design(frame))


def refit(data, y, t, q):
    reg, amount, orders, features, types = data
    assert not np.intersect1d(orders[t], orders[q]).size
    labels = np.zeros(len(orders), bool)
    labels[t] = y[t]
    return seq.fit(reg, amount, orders, labels, t, q), joint.score(features, types, labels, t, q)


def archive(name, ids):
    folder = ROOT / "artifacts" / name
    manifest = json.loads((ROOT / "reports" / name / "manifest.json").read_text())
    for k, file in (("sha256", "submission.csv"), ("model_sha256", "inputs.npz")):
        assert fr.cv.b.sha256(folder / file) == manifest[k]
    table = pd.read_csv(folder / "submission.csv")
    equal(table.PassengerId, ids)
    with np.load(folder / "inputs.npz") as z:
        equal(ids, z["ids" if "ids" in z else "passenger"])
        return table.Transported.to_numpy(), dict(z)


def verify(ids, scores, values):
    a, r = archive(zero.NAME, ids)
    b, s = archive(joint.NAME, ids)
    gaps = []
    for pred, record in [(scores, r["scores"]), (values, s["values"])]:
        gaps.append(float(abs(pred - record).max()))
        np.testing.assert_allclose(pred, record, atol=1e-9, rtol=0)
    edits = zero.apply(scores, r["margin"], r["direction"], r["zero"], r["common"])
    equal((r["parent"] >= 0.5) ^ edits, a)
    equal(s["parent"] >= 0.5, a)
    equal(a ^ joint.policies(values, a, s["confidence"])[joint.RULE], b)
    return dict(max_error=gaps, changes=[int(edits.sum()), int((b != a).sum())])


def ballots(active, mitra, tab, global_p, scores, values):
    start = mitra >= 0.5
    votes = [start]
    for p in (mitra, np.median([mitra, tab, global_p], axis=0)):
        confidence = np.abs(logit(p.clip(0.003, 0.997)))
        margin = np.where(start, confidence, -confidence)
        first = start ^ zero.apply(scores, margin, start, active, np.ones_like(active))
        second = first ^ (active & joint.policies(values, first, confidence)[joint.RULE])
        votes.extend([first, second])
    return votes


def panel(eta, stages, inner, shift, active, mitra, tab, global_p, scores, values):
    votes = ballots(active, mitra, tab, global_p, scores, values)
    results = np.stack([ve.replay(eta, stages, inner, shift, active, v) for v in votes]) >= 0.5
    equal(results[:, 7], np.tile(results[0, 7], (len(votes), 1)))
    return results[:, [0, 2, 7], :][:, :, active], results[0, 1, active]


def full(data, x, y, g, ids, cell):
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    scores, values = refit(data, y, t, q)
    checks = verify(ids[q], scores, values)
    print("Historical replay", checks, flush=True)
    eta, raw, tab = sv.layers("full", ids, y, t, q)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), raw)
    a = cell[q] == 4
    m = pd.read_csv(
        ROOT / "artifacts/proposal_online_first_counts15/test_probabilities.csv",
        converters={"probability": float},
    )
    equal(m.PassengerId, ids[q])
    equal(m.probability >= 0.5, ma.original(ids[q]))
    with np.load(fr.CACHE) as z:
        equal(z["ids"], ids[q])
        steps = np.stack([z[k] for k in et.STAGES])
        results, old = panel(
            eta, steps, inner, z["shift"], a, m.probability.to_numpy(), tab, raw[0], scores, values
        )
        equal(results[0, 2], z["combined"][a] >= 0.5)
    names, reference = fr.four_choice.scored()
    equal(names, ids[q])
    return checks, results, old, reference[a] >= 0.5


def hold(data, x, y, g, ids, cell):
    parts = []
    for k, (t, q, eta, stages, inner, shift, votes) in enumerate(ve.held_inputs(x, y, g, ids, cell)):
        a = cell[q] == 4
        m = ma.mf.forecasts(k, ids, t, q, y[t])
        scores, values = refit(data, y, t, q)
        z, old = panel(eta, stages, inner, shift, a, m, votes[2], votes[3], scores, values)
        parts.append((q[a], z, old, np.full(int(a.sum()), k)))
    return tuple(np.concatenate(u, axis=-1) for u in zip(*parts, strict=True))


def groups(pred, old):
    a = pred[0]
    b = pred[1:]
    changed = b != a
    return np.stack([changed, changed & b, changed & ~b, changed & (old == b), changed & (old != b)], axis=1)


def measure(pred, truth, old, fold, orders, test, prior, official, overlap):
    flags = groups(pred, old)
    delta = flags * np.where(pred[1:] == truth, 1, -1)[:, None, :]
    ci = ve.bootstrap(orders, delta[:, 0])
    masks = groups(test, prior)
    survive = masks & (test[1:] != official)[:, None, :]
    d = test[2] != official
    rows = dict(
        held_reference=int((pred[0] == truth).sum()),
        different_from_best=int((test[0] != official).sum()),
        iou=float((d & masks[1, 0]).sum() / (d | masks[1, 0]).sum()),
    )
    for j, key in enumerate(ARMS):
        changes = delta[j]
        net = changes.sum(1)
        equal([net[0], net[0]], [net[1] + net[2], net[3] + net[4]])
        rows[key] = dict(
            net=net.tolist(),
            fixed=(changes > 0).sum(1).tolist(),
            harmed=(changes < 0).sum(1).tolist(),
            folds=np.bincount(fold, weights=changes[0]).astype(int).tolist(),
            interval=ci[j].tolist(),
            test=masks[j].sum(1).tolist(),
            with_best=survive[j].sum(1).tolist(),
            retained_from_111=int((survive[j, 0] & overlap).sum()),
        )
    return rows


def run():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    cell = fr.cv.at.profiles(x, g)[0]
    data = designs(ids)
    equal(data[-1] == 0, cell >= 4)
    checks, test, prior, official = full(data, *args, cell)
    i, p, old, f = hold(data, *args, cell)
    assert len(i) == len(np.unique(i)) == 1637
    overlap = (test[0, 0] != test[0, 2]) & (official != test[0, 2])
    equal(overlap.sum(), 111)
    stats = {}
    for k, u, v in zip(NAMES, p, test, strict=True):
        r = stats[k] = measure(u, y[i], old, f, g[i], v, prior, official, overlap)
        print(
            k,
            r["different_from_best"],
            round(r["iou"], 4),
            *[r[a]["net"] for a in ARMS],
            r["combined"]["with_best"],
        )
    base = stats["mitra"]
    equal(base["combined"]["net"][0], 88)
    equal(base["keep_vote"]["net"][0], 20)
    equal(base["different_from_best"], 62)
    use = (
        stats["both"]["different_from_best"] < base["different_from_best"]
        and stats["both"]["iou"] > base["iou"]
    )
    result = dict(
        protocol="f42b9501",
        checks=checks,
        order=("all", "up", "down", "old_support", "only_new_support"),
        held=len(i),
        test=len(official),
        results=stats,
        replace_proxy=use,
        limits="Only the historic full-fit checks use original November packets. All five development folds use the training side alone. Confidence and prior decisions are substitutes. With_best is the number of simulated flips also changing the incumbent in that direction, not test accuracy.",
    )
    (fr.cv.REPORT / "receipt_votes.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
