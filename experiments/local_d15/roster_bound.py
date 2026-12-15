"""Bound possible classification changes from frozen outputs, without test labels."""

import json
from decimal import Decimal
import numpy as np
import pandas as pd
from experiments.local_d15 import monotone_bound as mb, full_roster as fr
from experiments.local_d15.extended_vote import ROOT, equal, me

PROTOCOL = "0c6ec277"
N = 4277
STAGES = (
    "combined",
    "prices",
    "bills",
    "neighbors",
    "food_density",
    "trappist",
    "payer_age",
    "payer_gap",
    "ranked",
    "blend",
    "global_pair",
)


def read(path):
    return (ROOT / "reports" / path).read_text()


def matches(score):
    # Allow the leaderboard to round or truncate the last shown decimal.
    v = Decimal(str(score))
    counts = [k for k in range(N + 1) if abs(Decimal(k) / N - v) < Decimal("0.00001")]
    assert len(counts) == 1
    return counts[0]


def count(P, best, cell):
    active = np.isfinite(P)
    assert active.any(1).all()
    cross = (active & ((P >= 0.5) != best[:, None])).any(1)
    _, group = np.unique(np.c_[cell, active], axis=0, return_inverse=True)
    tally = np.zeros((6, 3), int)
    for j in np.unique(group):
        i = np.flatnonzero((group == j) & cross)
        if not len(i):
            continue
        # Flipping a previous no requires a yes, and vice versa.
        score = P[i][:, active[i[0]]]
        assert np.isfinite(score).all()
        conflicts, edges = mb.certificate(score, ~best[i])
        tally[cell[i[0]]] += [len(i), conflicts, edges]
    total, pairs, edges = tally.sum(0).tolist()
    equal(total, cross.sum())
    return dict(
        disagree=total, disjoint_pairs=pairs, edges=edges, change_cap=total - pairs, by_cell=tally.tolist()
    )


def run():
    board = json.loads(read("rank_first/official.json"))
    current = json.loads(read("current_best_submission.json"))
    assert board["best_ref"] == current["submission_ref"] == "59879182"
    assert board["best_public_score"] == current["public_score"]
    n = matches(current["public_score"])
    needed = {
        str(item["rank"]): matches(item["score"]) - n for item in board["leaders"] if item["rank"] in (1, 3)
    }
    meta = json.loads(read("local_d15/full_roster.json"))
    assert me.sha(fr.CACHE) == meta["sha256"]
    ids = pd.read_csv(ROOT / "data/official/test.csv", usecols=["PassengerId"]).PassengerId
    assert ids.is_unique and len(ids) == N

    def file(name, sha):
        p = ROOT / "artifacts" / name
        assert me.sha(p) == sha
        data = pd.read_csv(p)
        equal(data.PassengerId, ids)
        assert data.Transported.dtype == bool
        return data.Transported.to_numpy()

    best = file(current["proposal"] + "/submission.csv", current["csv_sha256"])
    lower = file(
        "local_d15/8258edfe/matched_down.csv", json.loads(read("local_d15/outcome_risk.json"))["sha256"]
    )
    alternate = file(
        "local_d15/55a1c273/matched_both.csv",
        json.loads(read("local_d15/matched_both.json"))["packet"]["sha256"],
    )
    with np.load(fr.CACHE) as z:
        equal(z["ids"], ids)
        cell = z["cell"]
        equal(z["bases"][0], z["global_pair"])
        P = np.column_stack([*(z[k] for k in STAGES), *z["bases"][1:], z["price"], z["bill_estimate"]])
    all_rows = np.where(np.isfinite(P), P, P[:, :1])
    assert np.all((all_rows >= 0) & (all_rows <= 1))
    equal(np.bincount(cell), [meta["test"][k]["n"] for k in fr.NAMES])
    votes = np.c_[P, lower, alternate]
    full = P[:, 0] >= 0.5
    equal([np.count_nonzero(d != best) for d in (lower, alternate, full)], [75, 119, 317])
    assert not ((alternate != best) & (full == best)).any()
    cases = {
        "post_price": count(P[:, :5], best, cell),
        "one_rule_filled": count(all_rows, best, np.zeros_like(cell)),
        "by_cell_filled": count(all_rows, best, cell),
        "by_availability": count(P, best, cell),
        "with_both_files": count(votes, best, cell),
    }
    for result in cases.values():
        bound = result["change_cap"]
        result["best_case_accuracy"] = (n + bound) / N
        result["short_of_first_tie"] = max(0, needed["1"] - bound)
    potential = {}
    for key, v in [("down", lower), ("control", alternate), ("full", full)]:
        h = int((v != best).sum())
        potential[key] = dict(
            changed=h,
            maximum=(n + h) / N,
            fixes_to_tie_or_beat={a: (h + b + 1) // 2 if b <= h else None for a, b in needed.items()},
        )
    packet = dict(
        protocol=PROTOCOL,
        observed_at=board["observed_at"],
        n=N,
        reference=current["submission_ref"],
        correct=n,
        net_needed_to_tie=needed,
        original_cache=meta["sha256"],
        columns=(*STAGES, "regional", "earth", "price", "bill_estimate"),
        candidates=potential,
        comparison=cases,
        cell_names=fr.NAMES,
        cell_columns=["disagree", "matched_pairs", "all_conflicts"],
        limits="Only a change-count upper bound, assuming every change fixes an error. Requires monotone rules preserving unanimous 0.5 decisions in each specified group. No test outcomes are inferred.",
    )
    (me.REPORT / "roster_bound.json").write_text(json.dumps(packet, indent=2, allow_nan=False) + "\n")
    print(needed, potential, {k: v["change_cap"] for k, v in cases.items()})


if __name__ == "__main__":
    run()
