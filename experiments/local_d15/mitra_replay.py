"""Compare the frozen Mitra screen with six completed decisions, at aggregate level only."""

import json

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from experiments.local_d14 import four_choice as fc, vote_mismatch as vm
from experiments.local_d15 import mitra_agreement as ma
from experiments.local_d15.mitra_folds import ROOT, forecasts, equal

NAMES = (*vm.NAMES, "four_vote")
BATCH = ROOT / "reports/online_iteration_d14"


def moves(rows):
    a = rows.astype(int)
    return a[1:] - a[[0, 1, 1, 1, 1, 1]]


def full(args, fields):
    x, y, g, ids = args
    t, q = vm.same_vote.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(g)))
    assert not np.intersect1d(g[t], g[q]).size
    order = ids[q]
    eta, _, _ = vm.same_vote.layers("full", ids, y, t, q)
    packets = {}
    submitted = []
    for name in NAMES:
        base = vm.ART / f"proposal_d14_{name}"
        manifest = json.loads((base / "manifest.json").read_text())
        for path, field in [("submission.csv", "sha256"), ("prediction_packet.npz", "model_sha256")]:
            assert vm.sha256(base / path) == manifest[field]
        frame = pd.read_csv(base / "submission.csv")
        equal(frame.PassengerId, order)
        with np.load(base / "prediction_packet.npz") as z:
            equal(z["ids"], order)
            equal(vm.replay(z) >= 0.5, frame.Transported)
            packets[name] = {
                j: z[j]
                for j in z.files
                if j in {"inner", "stages", "ranked", "delta", "checks", "rows", "scores"}
            }
        submitted.append(frame.Transported.to_numpy(bool))
    old = vm.late_transfer.official(order)
    real = np.vstack((old >= 0.5, submitted))
    a = packets["extra_relaxed"]
    values = (
        packets["binary_vote"]["ranked"],
        a["stages"],
        a["inner"],
        packets["fare_posterior"]["delta"],
        vm.bill_response.pair_delta(fields, t, q, y[t])[0],
    )
    z = packets["four_vote"]
    j = z["rows"]
    equal(z["checks"][0], old[j])

    def run(vote, parent):
        labels = vm.classify(vote, parent, *values)
        last = labels[1].copy()
        select = (parent[j] < 0.5) & (~last[j]) & (z["checks"][1:] < 0.5).all(0) & (z["scores"] >= 0.6).all(0)
        last[j[select]] = True
        return np.vstack((labels, last))

    equal(run(vm.binary_vote.official_vote(order), old), real)
    m = ma.original(order)
    return moves(real), moves(run(m, vm.same_vote.reference(eta, m)))


def development(args, fields):
    x, y, g, ids = args
    predict, _, valid, _ = fc.m.u.setup(*args)
    flags, people, _ = fc.m.history_parts(*args, predict, valid, fc.b.historical)
    expected = json.loads((vm.REPORT / "four_boundary.json").read_text())["historical"]["no_food"]["net"]
    bound = np.concatenate(flags, axis=2)[:, fc.ARM] * (2 * y[np.concatenate(people)] - 1)
    equal([bound.min(0).sum(), bound.max(0).sum()], expected)
    parts = []
    for k in range(5):
        tag = f"fold{k}"
        t, q = vm.same_vote.get_rows(tag)
        assert not np.intersect1d(g[t], g[q]).size and max(q.max(), t.max()) < len(y)
        masked = np.full(len(y), -1)
        masked[t] = y[t]
        eta, raw, _ = vm.same_vote.layers(tag, ids, masked, t, q)
        vote = forecasts(k, ids, t, q, y[t]) >= 0.5
        parent = vm.same_vote.reference(eta, vote)
        with np.load(vm.CACHE / f"same_vote_{tag}.npz") as z:
            for key, val in dict(t=t, q=q, ids=ids[q], raw=raw, labels=y[t]).items():
                equal(z[key], val)
            data = [z[j] for j in ("ranked", "stages", "inner", "price")]
        bill = vm.bill_response.pair_delta(fields, t, q, y[t])[0]
        labels = vm.classify(vote, parent, *data, bill)
        final = labels[1].copy()
        j = np.flatnonzero(valid[q])
        equal(q[j], people[k])
        change = np.where(vote[j], flags[k][1, fc.ARM], flags[k][0, fc.ARM])
        assert not final[j[change]].any()
        final[j[change]] = True
        parts.append((q, np.full(len(q), k), moves(np.vstack((labels, final)))))
    idx, folds, changes = (np.concatenate(z, axis=-1) for z in zip(*parts, strict=True))
    assert len(idx) == len(np.unique(idx)) == 8532
    delta = changes * (2 * y[idx] - 1)
    assert expected[0] <= delta[-1].sum() <= expected[1]
    return folds, g[idx], delta


def run():
    args = vm.booking3.load_manifest()
    x, _, g, _ = args
    assert "Transported" not in x
    fields = vm.bill_response.design(x, g)[1]
    actual, proxy = full(args, fields)
    folds, orders, delta = development(args, fields)
    results = {}
    for name, a, p, d in zip(NAMES, actual, proxy, delta, strict=True):
        same = (a == p) & (a != 0)
        r = ma.vs.stats(folds, orders, d > 0, d != 0, same, p != 0)
        r.pop("jaccard")
        equal(same.sum(), r["overlap"])
        r["test_changes"] = int((a != 0).sum())
        r["sensitivity"] = ma.limits(r["fixed"], r["harmed"], r["overlap"], r["test_proxy"])
        r["selected"] = ma.screen(r)
        results[name] = r
    # Only compare the signs after all decisions are complete.
    history = json.loads((BATCH / "after.json").read_text())
    baseline = json.loads((BATCH / "authorization.json").read_text())["baseline_score"]
    for i, (name, attempt) in enumerate(zip(NAMES, history["batch_attempts"][4:], strict=True)):
        assert attempt["proposal"] == "proposal_d14_" + name and attempt["batch_number"] == i + 5
        receipt = attempt["evaluation"]
        score = float(receipt["Public Score"])
        assert score == history["official_batch_scores"][receipt["Submission Ref"]]
        results[name]["improved"] = score > baseline
        if i == 0:
            baseline = score
        print(name, results[name], flush=True)
    report = dict(
        protocol="0eebf2bc",
        selected=sum(r["selected"] for r in results.values()),
        selected_improved=sum(r["selected"] and r["improved"] for r in results.values()),
        results=results,
        limits="Retrospective diagnostic with known signs and shared data. All fits and thresholds fixed before scoring the v96 proxy. The six trials have different selection rules and overlapping inputs. Only aggregate outcomes are compared, after computing the screen.",
    )
    (ma.cv.REPORT / "mitra_replay.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
