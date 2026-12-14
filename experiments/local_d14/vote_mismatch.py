"""Compare repeated hypothetical votes with the actual starting points of trials five to nine."""

import json
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d14 import (
    bill_response,
    binary_vote,
    booking3,
    extra_transfer,
    fare_posterior,
    same_vote,
    late_transfer,
)
from experiments.local_d14.roster_contrasts import ART, CACHE, REPORT, odds, sha256
from online_iteration_d11 import replay

NAMES = ("late_stable", "extra_relaxed", "fare_posterior", "binary_vote", "bill_response")
equal = np.testing.assert_array_equal


def classify(vote, parent, ranked, stages, inner, price, bill):
    best, others = extra_transfer.decisions(np.zeros(len(vote), int), stages, inner, parent)
    locked = (parent >= 0.5) != (best >= 0.5)
    fare = fare_posterior.propose(best, locked, stages[-1], price)
    agreed = binary_vote.transfer(vote, parent, best, ranked, stages[-1], inner[:, -1])[0]["main"]
    revised = odds(best) + np.where(locked, 0, bill) >= 0
    return np.array(
        [parent >= 0.5, best >= 0.5, others["relaxed"]["main"] >= 0.5, fare >= 0.5, agreed >= 0.5, revised]
    )


def summarize(vote, parent, labels, y=None):
    mask = labels[1:] != labels[[0, 1, 1, 1, 1]]
    data = dict(
        rows=len(vote),
        disagree=int((labels[0] != vote).sum()),
        near=int((abs(parent - 0.5) < 0.075).sum()),
        changes=mask.sum(1).tolist(),
    )
    if y is not None:
        correct = (labels == y).sum(1)
        data.update(
            parent_correct=int(correct[0]),
            vote_correct=int((vote == y).sum()),
            net=(correct[1:] - correct[[0, 1, 1, 1, 1]]).tolist(),
        )
    return data, mask


def test(x, y, g, ids, fields):
    t, q = same_vote.get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(g)))
    order = ids[q]
    eta, _, _ = same_vote.layers("full", ids, y, t, q)
    vote = binary_vote.official_vote(order)
    parents = [same_vote.reference(eta, vote), late_transfer.official(order)]
    saved = {}
    outcomes = []
    for name in NAMES:
        tag = "proposal_d14_" + name
        base = ART / tag
        check = json.loads((base / "manifest.json").read_text())
        assert sha256(base / "submission.csv") == check["sha256"]
        assert sha256(base / "prediction_packet.npz") == check["model_sha256"]
        frame = pd.read_csv(base / "submission.csv")
        with np.load(base / "prediction_packet.npz") as z:
            equal(z["ids"], order)
            equal(frame.PassengerId, order)
            equal(replay(z) >= 0.5, frame.Transported)
            saved[name] = {k: z[k] for k in z.files if k in ("stages", "inner", "ranked", "delta", "parent")}
        outcomes.append(frame.Transported.to_numpy(bool))
    bill = bill_response.pair_delta(fields, t, q, y)[0]
    stages = saved["extra_relaxed"]
    values = (
        saved["binary_vote"]["ranked"],
        stages["stages"],
        stages["inner"],
        saved["fare_posterior"]["delta"],
        bill,
    )
    results = {}
    changes = []
    for name, parent in zip(("59376537", "59789584"), parents, strict=True):
        labels = classify(vote, parent, *values)
        if name == "59789584":
            equal(labels[1:], np.array(outcomes))
        results[name], mask = summarize(vote, parent, labels)
        changes.append(mask)
    results["overlap"] = (changes[0] & changes[1]).sum(1).tolist()
    results["different_starts"] = int(((parents[0] >= 0.5) != (parents[1] >= 0.5)).sum())
    return results


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    fields = bill_response.design(x, g)[1]
    result = dict(
        protocol="dee3d5fb",
        columns=NAMES,
        test=test(x, y, g, ids, fields),
        local={},
        limits="Retrospective diagnostic of already evaluated trials. Three sources share the same target, continuous models and orders. Count each common endpoint only once.",
    )
    print(result["test"], flush=True)
    rows = []
    tables = {}
    for k in range(5):
        tag = f"fold{k}"
        t, q = same_vote.get_rows(tag)
        assert not np.intersect1d(g[t], g[q]).size
        masked = np.full(len(y), -1)
        masked[t] = y[t]
        eta, raw, tab = same_vote.layers(tag, ids, masked, t, q)
        with np.load(CACHE / f"same_vote_{tag}.npz") as z:
            for key, v in dict(t=t, q=q, labels=y[t], ids=ids[q], raw=raw).items():
                equal(z[key], v)
            tree = z["tree"]
            args = [z[a] for a in ("ranked", "stages", "inner", "price")]
        bill = bill_response.pair_delta(fields, t, q, y[t])[0]
        blend = raw[:2].mean(0)
        for name, v in dict(main=tree.mean(0), tabicl=tab, combined=(tree.sum(0) + tab) / 3).items():
            for w in (0, 25, 50, 75, 100):
                if w == 100 and name != "main":
                    continue
                vote = v * (1 - w / 100) + blend * (w / 100) >= 0.5
                parent = same_vote.reference(eta, vote)
                values = classify(vote, parent, *args, bill)
                tables.setdefault((name, w), []).append((vote, parent, values))
        rows.append(q)
    i = np.concatenate(rows)
    assert len(i) == len(np.unique(i)) == 8532
    previous = json.loads((REPORT / "same_vote.json").read_text())
    latest = json.loads((REPORT / "bill_response.json").read_text())["votes"]["panels"]["matched"]
    for (name, w), folds in tables.items():
        vote, p, labels = (np.concatenate(a, axis=-1) for a in zip(*folds, strict=True))
        out, _ = summarize(vote, p, labels, y[i])
        if w == 0:
            equal(out["net"], [previous[name][j]["net"] for j in NAMES[:-1]] + [latest[name]["net"]])
        result["local"][f"{name}_{w}"] = out
        print(name, w, out["disagree"], out["near"], out["parent_correct"], out["net"])
    (REPORT / "vote_mismatch.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
