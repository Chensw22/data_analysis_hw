"""Recover cabin fields forced by passenger order and a distinct witness for every hidden berth."""

from itertools import permutations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components, maximum_bipartite_matching

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/cabin_slot_matching_d04"
REPORT = ROOT / "reports" / OUT.name


def forced_choices(edges):
    """For every compulsory passenger, list every slot they can occupy in a full matching."""
    graph = csr_matrix(edges)
    match = maximum_bipartite_matching(graph, perm_type="column")
    if (match < 0).any():
        raise ValueError(f"Only {(match >= 0).sum()} of {len(match)} hidden slots have distinct witnesses.")
    missing = graph.shape[1]
    slots, passengers = graph.nonzero()
    # A matched passenger can be released through a chain ending at a free passenger.
    # Within the compulsory set an alternative assignment must be on an alternating cycle.
    free = np.setdiff1d(np.arange(missing), match)
    sources = np.r_[match[slots], free]
    destinations = np.r_[passengers, np.full(len(free), missing)]
    paths = csr_matrix((np.ones(len(sources)), (sources, destinations)), shape=(missing + 1, missing + 1))
    reaches_free = breadth_first_order(paths.T.tocsr(), missing, return_predecessors=False)
    mandatory = np.ones(missing + 1, bool)
    mandatory[reaches_free] = False
    _, component = connected_components(paths, directed=True, connection="strong")
    allowed = mandatory[passengers] & (component[passengers] == component[match[slots]])
    options = {int(j): [] for j in np.flatnonzero(mandatory[:missing])}
    for i, j in zip(slots[allowed], passengers[allowed]):
        options[j].append(int(i))
    assert all(options.values())
    return options


def check_graph():
    rng = np.random.default_rng(927)
    for size in (2, 3, 4):
        for _ in range(24):
            a = rng.random((size, size + 1)) < 0.43
            a[np.arange(size), np.arange(size)] = True
            matches = np.array(
                [p for p in permutations(range(size + 1), size) if a[np.arange(size), p].all()]
            )
            want = {}
            for j in range(size + 1):
                if np.any(matches == j, axis=1).all():
                    want[j] = np.flatnonzero(np.any(matches == j, axis=0)).tolist()
            assert forced_choices(a) == want


def reconstruct(frame):
    ids = frame.PassengerId.to_numpy(str)
    assert np.all(ids[:-1] < ids[1:])
    groups = np.array([i[:4] for i in ids])
    visible = frame.Cabin.notna().to_numpy()
    pieces = frame.Cabin.str.split("/", expand=True)
    number = pd.to_numeric(pieces[1]).to_numpy(dtype=float, na_value=np.nan)
    lane = (pieces[0] + pieces[2]).fillna("?").to_numpy(str)
    unknown = np.flatnonzero(~visible)
    all_slots = []
    all_candidates = []
    for name in sorted(set(lane[visible])):
        riders = np.flatnonzero(lane == name)
        cabins = number[riders].astype(int)
        assert np.all(cabins[1:] >= cabins[:-1])
        assert np.all((np.diff(cabins) != 0) | (groups[riders[1:]] == groups[riders[:-1]]))
        values, first, count = np.unique(cabins, return_index=True, return_counts=True)
        prev_value, prev_row = -1, -1
        for c, start, total in zip(values, first, count):
            gap = int(c - prev_value - 1)
            if gap:
                available = np.flatnonzero((unknown > prev_row) & (unknown < riders[start]))
                assert len(available) >= gap
                for k in range(gap):
                    # Distinct ascending cabins require a strictly ordered subsequence
                    # even when some missing passengers shared one of those cabins.
                    all_slots.append((name, int(prev_value + k + 1)))
                    all_candidates.append(available[k : len(available) - gap + k + 1])
            prev_value, prev_row = c, riders[start + total - 1]
    edges = np.zeros((len(all_slots), len(unknown)), bool)
    for i, candidates in enumerate(all_candidates):
        edges[i, candidates] = True
    result = []
    for j, choices in forced_choices(edges).items():
        lanes = {all_slots[i][0] for i in choices}
        numbers = {all_slots[i][1] for i in choices}
        decks = {l[0] for l in lanes}
        sides = {l[1] for l in lanes}
        result.append(
            dict(
                PassengerId=ids[unknown[j]],
                Deck=next(iter(decks)) if len(decks) == 1 else "",
                Side=next(iter(sides)) if len(sides) == 1 else "",
                CabinNumber=next(iter(numbers)) if len(numbers) == 1 else -1,
                choices=len(choices),
                single_witness=any(len(all_candidates[i]) == 1 for i in choices),
            )
        )
    columns = ["PassengerId", "Deck", "Side", "CabinNumber", "choices", "single_witness"]
    return pd.DataFrame(result, columns=columns), dict(
        hidden_rows=len(unknown),
        required_slots=len(all_slots),
        compulsory_rows=len(result),
        edges=int(edges.sum()),
        matched_exact=sum(v["choices"] == 1 for v in result),
    )


def main():
    check_graph()
    frame = (
        pd.concat(
            [
                pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=["PassengerId", "Cabin"])
                for part in ("train", "test")
            ],
            ignore_index=True,
        )
        .sort_values("PassengerId")
        .reset_index(drop=True)
    )
    result, stats = reconstruct(frame)
    result.to_csv(OUT / "inferred.csv", index=False)
    report = dict(
        real=stats,
        assumptions="Within each deck-side lane the cabin numbers do not decrease in PassengerId order and recorded rooms are not shared across bookings. Assume that cabin numbers from zero through the largest observed in that lane were all allocated. Each unrecorded interior cabin needs a distinct resident among the missing rows. Terminal rooms beyond the observed maximum impose no demand.",
        check="Exact compulsory rows and possible slots agreed with exhaustive matching on 72 small graphs.",
        artificial_masks=[],
    )
    known = np.flatnonzero(frame.Cabin.notna().to_numpy())
    rng = np.random.default_rng(441)
    for batch in np.array_split(rng.permutation(known)[:1250], 5):
        masked = frame.copy()
        masked.loc[batch, "Cabin"] = np.nan
        answer, _ = reconstruct(masked)
        truth = frame.iloc[batch].set_index("PassengerId")
        joined = answer.set_index("PassengerId").join(truth, how="inner")
        parts = joined.Cabin.str.split("/", expand=True)
        exact = joined.choices == 1

        def score(values, field, committed):
            return dict(emitted=int(committed.sum()), correct=int(np.sum(committed & (values == field))))

        report["artificial_masks"].append(
            dict(
                masked=len(batch),
                forced=len(joined),
                exact=score(
                    joined.Deck + "/" + joined.CabinNumber.astype(str) + "/" + joined.Side,
                    joined.Cabin,
                    exact,
                ),
                deck=score(joined.Deck, parts[0], joined.Deck != ""),
                side=score(joined.Side, parts[2], joined.Side != ""),
                number=score(joined.CabinNumber, pd.to_numeric(parts[1]), joined.CabinNumber >= 0),
            )
        )
    (REPORT / "reconstruction.json").write_text(json.dumps(report, indent=2) + "\n")
    print(stats, [(r["exact"]["correct"], r["exact"]["emitted"]) for r in report["artificial_masks"]])


if __name__ == "__main__":
    for directory in (OUT, REPORT):
        directory.mkdir(exist_ok=True)
    main()
