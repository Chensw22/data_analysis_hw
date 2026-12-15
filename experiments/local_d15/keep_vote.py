"""Isolate the probability replacement on the real historical test vote and preserve later edits."""

import json
import hashlib
import numpy as np
import pandas as pd
from scipy.special import logit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import late_transfer
from experiments.local_d15 import receipt_votes as rv
from experiments.local_d15.receipt_votes import ma, ve, equal, sv, fr, et, ROOT

PROTOCOL = "3497b257"
OPTIONS = ("keep_vote", "stable", "combined")
MAIN = rv.NAMES.index("both")


def changes(eta, stages, inner, shift, active, votes):
    a, b = (ve.replay(eta, stages, inner, shift, active, v)[[0, 2, 7]] >= 0.5 for v in (False, True))
    values = np.where(np.stack(votes)[:, None, :], b, a).astype(int)
    start, held, last = values.transpose(1, 0, 2)
    stable = ((logit(inner[:, -1]) + shift) >= 0).sum(0)
    consistent = stable == 6 * held
    d = (held - start) * active
    return start.astype(bool), np.stack([d, d * consistent, (last - start) * active], axis=1)


def independent(eta, p, stages, inner, vote):
    # Calculate thresholds with odds, and the rank and support conditions independently.
    x = np.concatenate([stages[None], inner])
    a, b = x[:, 1], x[:, 2]

    def rank(s):
        return pd.DataFrame(abs(s - 0.5)).rank(axis=1).to_numpy()

    direction = ((b >= 0.5).astype(int) - (a >= 0.5)) * (rank(b) > rank(a))
    valid = (direction[0] != 0) & ((direction[1:] == direction[0]).sum(0) >= 4)
    odds = np.vstack([np.exp(eta), p / (1 - p)]) * np.where(vote, 2, 0.5)
    before = odds >= 1
    return np.where(valid & (before == (a[0] >= 0.5)), b[0] >= 0.5, before)


def full(args, cell, data):
    x, y, g, ids = args
    t, q = sv.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    assert not np.intersect1d(g[t], g[q]).size
    order = ids[q]
    vote = sv.binary_vote.official_vote(order)
    eta, raw, tab = sv.layers("full", ids, y, t, q)
    inner = et.refits(None, "test", x, y, g, ids, np.zeros(len(q), int), raw)
    names, p = fr.four_choice.scored()
    equal(names, order)
    official = p >= 0.5
    protected = official != (late_transfer.official(order) >= 0.5)
    equal(protected.sum(), 34)
    model = pd.read_csv(
        ROOT / "artifacts/proposal_online_first_counts15/test_probabilities.csv",
        converters={"probability": float},
    )
    equal(model.PassengerId, order)
    a = cell[q] == 4
    scores, values = rv.refit(data, y, t, q)
    rv.verify(order, scores, values)
    votes = rv.ballots(a, model.probability.to_numpy(), tab, raw[0], scores, values)
    with np.load(fr.CACHE) as z:
        equal(z["ids"], order)
        stages = np.stack([z[k] for k in et.STAGES])
        start, delta = changes(eta, stages, inner, z["shift"], a, votes + [vote])
        old, new = independent(eta, z["combined"], stages, inner, vote)
    real = delta[-1] * ((start[-1] == official) & ~protected)
    sim = delta[MAIN]
    equal(old[a], start[-1, a])
    equal(real[0], (new.astype(int) - old.astype(int)) * a * (old == official) * ~protected)
    equal(int((delta[-1, 0] * (start[-1] == official) != 0).sum()), 19)
    pred = official ^ (real[0] != 0)
    equal(pred[protected], official[protected])
    equal(pred.astype(int) - official, real[0])
    out = {}
    for name, d, r in zip(OPTIONS, sim, real, strict=True):
        overlap = int(((d == r) & (r != 0)).sum())
        union = int(((d != 0) | (r != 0)).sum())
        out[name] = dict(
            simulated=int((d != 0).sum()),
            real=int((r != 0).sum()),
            overlap=overlap,
            iou=overlap / union if union else 0,
            up=int((r > 0).sum()),
            down=int((r < 0).sum()),
            orders=len(np.unique(g[q][r != 0])),
            protected_overlap=int(((d != 0) & protected).sum()),
        )
    print("Real vote", out, flush=True)
    return out, order, pred


def historical(args, cell, data):
    x, y, g, ids = args
    folds = []
    for k, (t, q, eta, stages, inner, shift, base) in enumerate(ve.held_inputs(*args, cell)):
        active = cell[q] == 4
        mitra = ma.mf.forecasts(k, ids, t, q, y[t])
        scores, values = rv.refit(data, y, t, q)
        votes = rv.ballots(active, mitra, base[2], base[3], scores, values)
        _, delta = changes(
            eta, stages, inner, shift, active, votes + [np.zeros(len(q), bool), np.ones(len(q), bool)]
        )
        folds.append((q, np.full(len(q), k), delta))
    idx, f, d = (np.concatenate(v, axis=-1) for v in zip(*folds, strict=True))
    assert len(idx) == len(np.unique(idx)) == 8532
    gain = d * (2 * y[idx] - 1)
    proxy = gain[:-2]
    low = proxy.min(0)
    high = proxy.max(0)
    own = proxy[MAIN]
    extreme = gain[-2:]
    bounds = np.stack([low, high, extreme.min(0), extreme.max(0)])
    ci = ve.bootstrap(g[idx], np.vstack([low, own]))
    out = {}
    previous = json.loads((fr.cv.REPORT / "receipt_votes.json").read_text())["results"]
    for j, key in enumerate(OPTIONS):
        net = proxy[:, j].sum(1)
        if key != "stable":
            equal(net, [previous[v][key]["net"][0] for v in rv.NAMES])
        out[key] = dict(
            fixed=int((own[j] > 0).sum()),
            harmed=int((own[j] < 0).sum()),
            by_fold=np.bincount(f, weights=own[j]).astype(int).tolist(),
            by_proxy=net.tolist(),
            interval=ci[j + 3].tolist(),
            worst_interval=ci[j].tolist(),
            bounds=bounds[:, j].sum(1).tolist(),
        )
    return out


def archive(order, pred, keep, *, output=None):
    assert len(order) == len(set(order)) == 4277
    prior = []
    for path in (ROOT / "reports").glob("*/online_attempts/*.json"):
        meta = json.loads(path.read_text())
        csv = ROOT / "artifacts" / path.parents[1].name / "submission.csv"
        assert fr.cv.b.sha256(csv) == meta["file_sha256"]
        frame = pd.read_csv(csv)
        equal(frame.PassengerId, order)
        prior.append(int(np.count_nonzero(frame.Transported.to_numpy() != pred)))
    assert len(prior) >= 242
    content = pd.DataFrame(dict(PassengerId=order, Transported=pred)).to_csv(index=False).encode()
    digest = hashlib.sha256(content).hexdigest()
    result = dict(checked=len(prior), minimum_difference=min(prior), sha256=digest, saved=False)
    if keep and min(prior) > 0:
        path = output or ma.mf.OUT.parent / PROTOCOL / "keep_vote.csv"
        path.parent.mkdir(exist_ok=True)
        if path.exists():
            assert fr.cv.b.sha256(path) == digest
        else:
            path.write_bytes(content)
        frame = pd.read_csv(path)
        equal(frame.PassengerId, order)
        equal(frame.Transported, pred)
        assert fr.cv.b.sha256(path) == digest
        result.update(saved=True, file=str(path.relative_to(ROOT)))
    return result


def run():
    args = fr.cv.b.load_manifest()
    x, y, g, ids = args
    assert "Transported" not in x
    cell = fr.cv.at.profiles(x, g)[0]
    data = rv.designs(ids)
    test, order, pred = full(args, cell, data)
    dev = historical(args, cell, data)
    a = dev["keep_vote"]
    keep = a["worst_interval"][0] > 0 and min(a["by_fold"]) >= 0 and test["keep_vote"]["iou"] >= 0.70
    out = archive(order, pred, keep)
    print(dev, out)
    report = dict(
        protocol=PROTOCOL,
        proxy_order=rv.NAMES,
        protected=34,
        development=dev,
        test=test,
        candidate=out,
        bounds_order=("min_across_five", "max_across_five", "arbitrary_min", "arbitrary_max"),
        limits="Reuses development orders. Five plausible substitutes do not recover the true historical held vote. The arbitrary limits include both possible votes per person. Only test predictions can protect the 34 known changes. The candidate is local only.",
    )
    (fr.cv.REPORT / "keep_vote.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
