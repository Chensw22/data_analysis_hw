"""Reapply the original binary log-odds term to both stages of a calibration change."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14 import booking3, booking3_eval, confidence_rank, extra_transfer, late_stable
from experiments.local_d14.roster_contrasts import ART, CACHE, REPORT, odds, sha256
from scored_context_incumbent import verified_packet

VOTE_WEIGHT = np.log(2.0)


def official_vote(ids):
    csv = ART / "proposal_d01_replicated_missing_receipts/submission.csv"
    assert sha256(csv) == "d35d3180fd97e8dfe50bc4929906d7ec3a4289fa9b0df70056cea1228281b1ab"
    table = pd.read_csv(csv)
    np.testing.assert_array_equal(table.PassengerId, ids)
    vote = table.Transported.to_numpy(bool)
    packet, submission = verified_packet(
        "proposal_rank_first_causilo_incumbent", "prediction_packet.npz", "59254610", "0.83235"
    )
    with np.load(packet) as z:
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(vote, z["parent"])
        assert z["weight"] == 2
        np.testing.assert_array_equal(
            odds(z["raw"]) + np.where(vote, VOTE_WEIGHT, -VOTE_WEIGHT) >= 0, submission.Transported
        )
    return vote


def tree_votes(key, matrices, g, y, ids, fold):
    # Hold out the whole order even for the auxiliary vote.
    path = CACHE / f"binary_vote_{key}.npz"
    if path.exists():
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[: len(y)])
            np.testing.assert_array_equal(z["fold"], fold)
            return z["tree"]
    tree = np.full((2, len(y)), np.nan)
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert not np.intersect1d(g[t], g[q]).size
        tree[:, q] = confidence_rank.trees(matrices, g, t, y[t], q)
    assert np.isfinite(tree).all()
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, ids=ids[: len(y)], fold=fold, tree=tree)
    temp.replace(path)
    return tree


def arms(key, matrices, g, y, ids, f, raw, refs):
    if key == "test":
        yield "official", official_vote(ids[len(y) :]), refs["official"]
        return
    tree = tree_votes(key, matrices, g, y, ids, f)
    center = tree.mean(0)
    blend = (raw[0] + raw[1]) / 2
    configs = dict(
        main=(center, blend),
        compact=(tree[0], blend),
        budget=(tree[1], blend),
        regional=(center, raw[1]),
        global_pair=(center, raw[0]),
    )
    if key == "aligned":
        other = extra_transfer.replicate(f, g, ids)
        configs.update(tabicl=(other["tabicl"], blend), committee=(other["committee"], blend))
    for name, (p, base) in configs.items():
        vote = p >= 0.5
        yield name, vote, expit(odds(base) + np.where(vote, VOTE_WEIGHT, -VOTE_WEIGHT))


def transfer(vote, parent, best, ranked, final, inner_final):
    offset = np.where(vote, VOTE_WEIGHT, -VOTE_WEIGHT)
    before = odds(ranked) + offset
    after = odds(final) + offset
    target = after >= 0
    held = best >= 0.5
    allowed = (held == (parent >= 0.5)) & (held == (before >= 0)) & (held != target)
    support = (((odds(inner_final) + offset) >= 0) == target).sum(0)
    improved = abs(after) > abs(odds(best))
    primary = allowed & improved & (support >= 4)
    relaxed = allowed & (support >= 4)
    strict = primary & (support == 6)
    assert not np.any(primary & ((parent >= 0.5) != held))
    p = expit(after)
    variants = {
        k: np.where(use, p, best)
        for k, use in (("main", primary), ("no_margin", relaxed), ("all_six", strict))
    }
    return variants, support


def stats(vote, parent, best, ranked, variants, support, y, g, f):
    p = variants["main"]
    changed = (p >= 0.5) != (best >= 0.5)
    out = dict(
        rows=len(p),
        vote_disagreement=int(np.sum(vote != (parent >= 0.5))),
        near_boundary=int(np.sum(abs(parent - 0.5) < 0.075)),
        locked=int(np.sum((parent >= 0.5) != (best >= 0.5))),
        changes=int(changed.sum()),
        support=np.bincount(support[changed], minlength=7).tolist(),
    )
    for name, flag in (
        ("up", p >= 0.5),
        ("down", p < 0.5),
        ("restores_vote", vote == (p >= 0.5)),
        ("agrees_ranked", (ranked >= 0.5) == (p >= 0.5)),
    ):
        use = flag & changed
        out[name] = dict(count=int(use.sum()))
        if y is not None:
            out[name]["fixed"] = int(np.sum(use & ((p >= 0.5) == y)))
    if y is not None:
        out["main"] = booking3_eval.summary(y, g, f, best, p)
        for name in ("no_margin", "all_six"):
            row = booking3_eval.summary(y, g, f, best, variants[name])
            out[name] = [row[k] for k in ("fixed", "harmed", "net")]
    else:
        out["variant_changes"] = {
            name: int(np.sum((b >= 0.5) != (best >= 0.5))) for name, b in variants.items()
        }
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    matrices = confidence_rank.matrices(ids)
    cell = extra_transfer.profiles(x, g)[0]
    report = dict(
        protocol="9b60eb4",
        reference="59849904",
        vote="59199611",
        panels={},
        limits="Only test has the original vote. Proxies use disjoint training orders but reuse labels across panels. Extrapolation to the scored reference remains uncertain.",
    )
    for key in ("test", *extra_transfer.KEYS):
        f, raw, stages, refs = extra_transfer.source(key, x, y, g, ids)
        inner = extra_transfer.refits(None, key, x, y, g, ids, f, raw)
        blend = (raw[0] + raw[1]) / 2
        # The aligned cache contains predictions outside the Earth-payer branch too.
        use = cell[n:] < 2 if key == "test" else cell[:n] < 2
        ranked = np.where(use, 0.5 * (raw[2] + blend), blend)
        if key == "test":
            with np.load(CACHE / "aligned.npz") as data:
                np.testing.assert_array_equal(data["ids"], ids)
                np.testing.assert_allclose(ranked, data["paid"][n:], atol=1e-12, rtol=0)
        else:
            np.testing.assert_allclose(ranked, refs["ranked"], atol=1e-12, rtol=0)
        for name, vote, parent in arms(key, matrices, g, y, ids, f, raw, refs):
            best = extra_transfer.decisions(f, stages, inner, parent)[0]
            variants, count = transfer(vote, parent, best, ranked, stages[-1], inner[:, -1])
            if key == "test":
                order, current = late_stable.scored()
                np.testing.assert_array_equal(ids[n:], order)
                np.testing.assert_allclose(best, current, atol=1e-12, rtol=0)
                row = report["test"] = stats(vote, parent, best, ranked, variants, count, None, None, None)
                assert row["locked"] == 24 and row["changes"] == 13
                print(row, flush=True)
            else:
                panel = report["panels"].setdefault(key, {})
                row = panel[name] = stats(vote, parent, best, ranked, variants, count, y, g, f)
                print(
                    key,
                    name,
                    row["main"]["net"],
                    row["main"]["by_fold"],
                    row["changes"],
                    row["restores_vote"],
                    flush=True,
                )
    (REPORT / "binary_vote.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
