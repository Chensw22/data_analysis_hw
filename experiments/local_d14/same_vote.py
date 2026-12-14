"""Replay 59376537 using only continuous models trained on the same set of eligible bookings.

Use the historical vote only on test. For evaluation, plug in votes from models
trained exclusively on the same outer training orders as the continuous paths.
"""

import json

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    binary_vote,
    booking3,
    booking3_eval,
    confidence_rank,
    extra_transfer,
    fare_posterior,
    late_transfer,
    submit_replay,
)
from experiments.local_d14.roster_contrasts import ART, CACHE, REPORT, odds, sha256
from experiments.receipt_index_directions_d05.run import get_rows
from scored_context_incumbent import verified_packet

equal = np.testing.assert_array_equal
ORDINARY = ART / "causilo_four_member_context_d02"


def global_scores(tag, t, q, ids):
    if tag == "full":
        a = pd.read_csv(
            ART / "causilo_fullfit_d02/full_fit_probabilities.csv", converters={"probability": float}
        )
        equal(a.PassengerId, ids[q])
        with np.load(ART / "causilo_seed17771_d02/fullfit.npz") as b:
            equal(b["train"], t)
            equal(b["ids"], ids[q])
            return a.probability.to_numpy(float), b["probability"].astype(float)
    # Some historical global fits also predicted 161 rows missing from the other paths.
    with (
        np.load(ART / f"causilo_full_d02/{tag}.npz") as a,
        np.load(ART / f"causilo_seed17771_d02/{tag}.npz") as b,
    ):
        for data in (a, b):
            equal(data["train"], t)
        equal(a["ids"], b["ids"])
        rows = pd.Index(a["ids"]).get_indexer(ids[q])
        assert (rows >= 0).all()
        return a["p"][rows].astype(float), b["probability"][rows].astype(float)


def layers(tag, ids, labels, t, q):
    def check(support):
        assert np.isin(support, t).all()

    # No historical parent predictions enter these corrections.
    first, second = global_scores(tag, t, q, ids)
    with np.load(ORDINARY / f"{tag}_ordinary.npz") as z:
        equal(z["train"], t)
        equal(z["query"], q)
        ordinary = z["p"].astype(float)
    four, eight = np.full((2, len(q)), np.nan)
    for j in range(6):
        path = ORDINARY / f"{tag}_cluster{j}.npz"
        with np.load(path) as a, np.load(ART / "causilo_eight_context_members_d03" / path.name) as b:
            check(a["train"])
            equal(a["query"], b["q"])
            equal(b["ids"], ids[a["query"]])
            assert b["source_sha256"].item() == sha256(path)
            idx = np.searchsorted(q, a["query"])
            equal(q[idx], a["query"])
            assert np.isnan(four[idx]).all()
            four[idx], eight[idx] = a["p"], b["p"]
    with np.load(ART / f"roster_cells_d14/{tag}.npz") as z:
        for k, v in dict(t=t, q=q, ids=ids[q], labels=labels[t], weights=booking3.WEIGHT).items():
            equal(z[k], v)
        paid = z["pred"][1]
    raw = np.stack(((first + second) / 2, four, paid))
    src = ART / f"tabicl_cluster_context_d02/{tag}_ordinary.npz"
    with np.load(src) as z, np.load(ART / "tabicl_four_view_d03" / src.name) as a:
        check(z["support"])
        equal(z["support_labels"], labels[z["support"]])
        equal(z["support_ids"], ids[z["support"]])
        equal(z["ask"], q)
        equal(a["query"], q)
        assert a["source_hash"].item() == sha256(src)
        tab = a["p"]
    directory = ART / "tabicl_row_representation_d03"
    other = ART / "tabicl_label_sensitive_distance_d04"
    name = f"{tag}_geometry.npz"
    repr_p, sensitive = np.full((2, len(q)), np.nan)
    with np.load(directory / name) as a, np.load(other / name) as b:
        equal(a["train"], t)
        equal(a["query"], q)
        equal(b["train"], t)
        equal(b["q"], q)
        check(a["anchor"])
        check(b["anchor"])
        assert b["source"].item() == sha256(directory / name)
        for j in range(6):
            i = a["assign"] == j
            support = a["support"][j]
            check(support)
            with np.load(directory / f"{tag}_cluster{j}.npz") as z:
                equal(z["support"], support)
                equal(z["query"], q[i])
                repr_p[i] = z["p"]
            i = b["assignments"][0] == j
            support = b["supports"][0, j]
            check(support)
            with np.load(other / f"{tag}_true{j}.npz") as z:
                equal(z["training"], ids[support])
                equal(z["labels"], labels[support])
                equal(z["ids"], ids[q[i]])
                sensitive[i] = z["p"]
    corrections = []
    for suffix in ("", "_reversed"):
        with np.load(ART / f"booking_conformity_ranks_d04/{tag}{suffix}.npz") as z:
            equal(z["q"], q)
            equal(z["ids"], ids[q])
            for k in ("donors", "calibration", "readout"):
                assert np.isin(z[k], ids[t]).all()
            corrections.append(odds(z["real"]) - odds(z["control"]))
    # Three half-weighted log-odds differences telescope to the eight-region minus ordinary four-member term.
    eta = (
        odds(first)
        + 0.5 * (odds(eight) - odds(ordinary))
        + 0.5 * (odds(repr_p) - odds(tab))
        + 0.25 * (odds(sensitive) - odds(repr_p))
        + 0.25 * np.mean(corrections, axis=0)
    )
    assert np.isfinite(raw).all() and np.isfinite(eta).all()
    return eta, raw, tab


def reference(eta, vote):
    return expit(eta + np.where(vote, np.log(2.0), -np.log(2.0)))


def check_test(x, y, g, ids):
    t, q = get_rows("full")
    equal(t, np.arange(len(y)))
    equal(q, np.arange(len(y), len(ids)))
    assert not np.intersect1d(g[t], g[q]).size
    eta, raw, tab = layers("full", ids, y, t, q)
    vote = binary_vote.official_vote(ids[q])
    pred = reference(eta, vote)
    packet, frame = verified_packet(
        "proposal_rank_first_crossfit_conformity_ranks", "prediction_packet.npz", "59376537", "0.83586"
    )
    equal(frame.PassengerId, ids[q])
    equal(frame.Transported, pred >= 0.5)
    with np.load(packet) as z:
        equal(z["ids"], ids[q])
        restored = expit(odds(z["parent"]) + z["weight"] * (odds(z["new"]) - odds(z["old"])))
    official = late_transfer.official(ids[q])
    with np.load(CACHE / "aligned.npz") as z:
        equal(z["ids"], ids)
        for p, k in zip(raw, ("global_pair", "regional", "ranked"), strict=True):
            np.testing.assert_allclose(p, z[k][q], atol=1e-11, rtol=0)
    return dict(
        rows=len(q),
        different_from_59376537=int(np.sum((restored >= 0.5) != (pred >= 0.5))),
        max_probability_gap=float(np.max(abs(restored - pred))),
        different_from_59789584=int(np.sum((official >= 0.5) != (pred >= 0.5))),
    )


def build(x, y, g, ids, tag, matrices, z):
    t, q = get_rows(tag)
    assert not np.intersect1d(g[t], g[q]).size
    assert t.max() < len(y) and q.max() < len(y)
    labels = np.full(len(y), -1)
    labels[t] = y[t]
    eta, raw, tab = layers(tag, ids, labels, t, q)
    path = CACHE / f"same_vote_{tag}.npz"
    if path.exists():
        with np.load(path) as data:
            for k, v in dict(ids=ids[q], t=t, q=q, labels=y[t], raw=raw).items():
                equal(data[k], v)
            return q, eta, tab, dict((k, data[k]) for k in ("tree", "stages", "inner", "ranked", "price"))
    tree = confidence_rank.trees(matrices, g, t, y[t], q)
    full = submit_replay.predict(x, g, ids, t, y[t], q, raw)
    stages = np.stack([full[key] for key in extra_transfer.STAGES])
    inner = extra_transfer.calibrate(x, g, ids, t, y[t], q, raw)
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    teacher = booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
    price = fare_posterior.estimate(z, t, y[t], teacher, q)
    out = dict(tree=tree, stages=stages, inner=inner, ranked=full["ranked"], price=price)
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, t=t, q=q, ids=ids[q], labels=y[t], raw=raw, **out)
    temp.replace(path)
    return q, eta, tab, out


def stats(y, g, fold, vote, parent, ranked, pairs):
    out = dict(
        rows=len(parent),
        near_boundary=int((abs(parent - 0.5) < 0.075).sum()),
        vote_disagreement=int(((parent >= 0.5) != vote).sum()),
        parent_correct=int(np.sum((parent >= 0.5) == y)),
    )
    for key, (base, trial) in pairs.items():
        changed = (trial >= 0.5) != (base >= 0.5)
        row = out[key] = booking3_eval.summary(y, g, fold, base, trial)
        for field, flag in (
            ("up", trial >= 0.5),
            ("down", trial < 0.5),
            ("agrees_ranked", (ranked >= 0.5) == (trial >= 0.5)),
        ):
            m = changed & flag
            row[field] = [int(m.sum()), int(np.sum(m & ((trial >= 0.5) == y)))]
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x
    report = dict(
        protocol="19d1b34",
        coverage="8532 of 8693. No estimates for the 161 rows lacking matching predictions. No legacy hard decisions in local predictions. All component predictions use outer training orders only. Prior development included these labels.",
        test=check_test(x, y, g, ids),
    )
    assert report["test"]["max_probability_gap"] < 1e-6 and report["test"]["different_from_59376537"] == 0
    print(report["test"], flush=True)
    matrices = confidence_rank.matrices(ids)
    z = fare_posterior.features(fare_posterior.evidence(x, 0))
    rows = []
    fold = []
    groups = {}
    overlaps = []
    for k in range(5):
        q, eta, tab, data = build(x, y, g, ids, f"fold{k}", matrices, z)
        rows.append(q)
        fold.append(np.full(len(q), k))
        tree, stages, inner, ranked, price = (data[j] for j in ("tree", "stages", "inner", "ranked", "price"))
        choices = dict(main=tree.mean(0), tabicl=tab, combined=(tree.sum(0) + tab) / 3)
        for name, v in choices.items():
            vote = v >= 0.5
            parent = reference(eta, vote)
            best, more = extra_transfer.decisions(np.zeros(len(q), int), stages, inner, parent)
            locked = (parent >= 0.5) != (best >= 0.5)
            fare = fare_posterior.propose(best, locked, stages[-1], price)
            suggested, _ = binary_vote.transfer(vote, parent, best, ranked, stages[-1], inner[:, -1])
            keep = suggested["main"]
            relaxed = more["relaxed"]["main"]
            equal(best[locked], keep[locked])
            r = groups.setdefault(name, [])
            r.append(np.stack((vote, parent, ranked, best, relaxed, fare, keep)))
            if name == "main":
                overlaps.append(
                    int(np.sum(((relaxed >= 0.5) != (best >= 0.5)) & ((keep >= 0.5) != (best >= 0.5))))
                )
        print(k, len(q), "checked", flush=True)
    i = np.concatenate(rows)
    assert len(np.unique(i)) == len(i) == 8532 and len(y) - len(i) == 161
    f = np.concatenate(fold)
    report["rows"] = len(i)
    report["overlap_with_relaxed_by_fold"] = overlaps
    for name, bank in groups.items():
        vote, parent, ranked, best, relaxed, fare, proposed = np.column_stack(bank)
        assert np.isfinite([parent, ranked, best, relaxed, fare, proposed]).all()
        pairs = dict(
            late_stable=(parent, best),
            extra_relaxed=(best, relaxed),
            fare_posterior=(best, fare),
            binary_vote=(best, proposed),
        )
        out = report[name] = stats(y[i], g[i], f, vote.astype(bool), parent, ranked, pairs)
        print(name, out["near_boundary"], out["vote_disagreement"], out["parent_correct"])
        for k in pairs:
            a = out[k]
            print(k, a["fixed"], a["harmed"], a["net"], a["by_fold"], a["orders"]["interval"], flush=True)
    (REPORT / "same_vote.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
