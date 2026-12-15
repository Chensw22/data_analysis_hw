"""Enumerate feasible fields after assigning every unregistered passenger to a physical room."""

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix

if __package__:
    from .matching import OUT, REPORT
else:
    from matching import OUT, REPORT

ROOT = Path(__file__).resolve().parents[2]


def complete(frame, planet_filter, *, share_outside_g=None):
    ids = frame.PassengerId.to_numpy(str)
    assert np.all(ids[1:] > ids[:-1])
    group = np.array([s[:4] for s in ids])
    raw = frame.Cabin.str.split("/", expand=True)
    visible = frame.Cabin.notna().to_numpy()
    unknown = np.flatnonzero(~visible)
    num = pd.to_numeric(raw[1]).to_numpy(float, na_value=np.nan)
    lane = (raw[0] + raw[2]).fillna("?").to_numpy(str)
    group_side = {}
    group_room = {}
    owner = {}
    for r in np.flatnonzero(visible):
        lane_id, c = lane[r], int(num[r])
        assert group_side.setdefault(group[r], lane_id[1]) == lane_id[1]
        assert group_room.setdefault((group[r], lane_id[0]), (lane_id, c)) == (lane_id, c)
        assert owner.setdefault((lane_id, c), group[r]) == group[r]
    planet = frame.HomePlanet.groupby(group).transform("first").fillna("?").to_numpy(str)
    assert frame.HomePlanet.groupby(group).nunique().max() == 1
    if share_outside_g is not None:
        share_outside_g = np.asarray(share_outside_g, dtype=bool)
        assert share_outside_g.shape == (len(ids),)
        known_decks = defaultdict(set)
        locked = {}
        for r in np.flatnonzero(visible & share_outside_g):
            if lane[r][0] != "G":
                assert locked.setdefault(group[r], lane[r][0]) == lane[r][0]
        for booking, level in group_room:
            known_decks[booking].add(level)
    allowed_planets = defaultdict(set)
    for lane_id, p in zip(lane[visible], planet[visible]):
        allowed_planets[lane_id[0]].add(p)
    # A number of -1 represents some room beyond this lane's observed maximum.
    # This option carries no known cabin number and creates no new required room.
    variables = []
    by_row = defaultdict(list)
    by_lane = defaultdict(list)
    by_group = defaultdict(list)
    gaps = {}
    for lane_id in sorted(set(lane[visible])):
        residents = np.flatnonzero(lane == lane_id)
        pos = num[residents].astype(int)
        assert np.all(np.diff(pos) >= 0)
        peak = pos[-1]
        for c in sorted(set(range(peak + 1)) - set(pos)):
            gaps[lane_id, c] = []
        for r in unknown:
            if group_side.get(group[r], lane_id[1]) != lane_id[1]:
                continue
            if planet_filter and planet[r] != "?" and planet[r] not in allowed_planets[lane_id[0]]:
                continue
            # A restricted passenger outside G must share the deck of every companion.
            if share_outside_g is not None and share_outside_g[r] and lane_id[0] != "G":
                if known_decks[group[r]] - {lane_id[0]}:
                    continue
            if share_outside_g is not None:
                # A visible restricted member outside G also fixes the missing member's deck.
                if locked.get(group[r], lane_id[0]) != lane_id[0]:
                    continue
            point = int(np.searchsorted(residents, r))
            lo = pos[point - 1] if point else 0
            hi = pos[point] if point < len(pos) else peak
            domain = list(range(lo, hi + 1))
            if point == len(pos):
                domain.append(-1)
            for c in domain:
                if (lane_id, c) in owner and owner[lane_id, c] != group[r]:
                    continue
                if group_room.get((group[r], lane_id[0]), (lane_id, c)) != (lane_id, c):
                    continue
                j = len(variables)
                variables.append((r, lane_id, int(c)))
                by_lane[lane_id].append(j)
                by_row[r].append(j)
                by_group[group[r]].append(j)
                if (lane_id, c) in gaps:
                    gaps[lane_id, c].append(j)
    assert all(by_row[r] for r in unknown) and all(gaps.values())
    clauses = []
    lower = []
    upper = []

    def add(indices, lb, ub):
        clauses.append(indices)
        lower.append(lb)
        upper.append(ub)

    for r in unknown:
        add(by_row[r], 1, 1)
    for options in gaps.values():
        add(options, 1, np.inf)
    conflicts = set()
    for indices in by_lane.values():
        # Variables for each lane are already in passenger order.
        for ii, j in enumerate(indices):
            r, lane_id, c = variables[j]
            for k in indices[ii + 1 :]:
                s, _, d = variables[k]
                if r == s:
                    continue
                reversed_number = d >= 0 and (c < 0 or c > d)
                shared = c >= 0 and c == d and group[s] != group[r]
                if reversed_number or shared:
                    conflicts.add((j, k))
    for indices in by_group.values():
        for ii, j in enumerate(indices):
            r, lane_id, c = variables[j]
            for k in indices[ii + 1 :]:
                s, m, d = variables[k]
                cross = (
                    share_outside_g is not None
                    and lane_id[0] != m[0]
                    and ((share_outside_g[r] and lane_id[0] != "G") or (share_outside_g[s] and m[0] != "G"))
                )
                if r != s and (lane_id[1] != m[1] or (lane_id[0] == m[0] and c != d) or cross):
                    conflicts.add((j, k))
    for pair in sorted(conflicts):
        add(pair, -np.inf, 1)
    row = np.repeat(np.arange(len(clauses)), [len(c) for c in clauses])
    col = np.concatenate(clauses)
    matrix = csr_matrix((np.ones(len(row)), (row, col)), shape=(len(clauses), len(variables)))
    constraints = LinearConstraint(matrix, lower, upper)
    exposed = np.zeros(len(variables), bool)
    solves = 0
    while not exposed.all():
        objective = -(~exposed).astype(float)
        result = milp(
            objective,
            integrality=np.ones(len(exposed)),
            bounds=Bounds(0, 1),
            constraints=constraints,
            options={"mip_rel_gap": 0.0},
        )
        assert result.success, result.message
        assignment = np.rint(result.x).astype(int)
        assert np.allclose(result.x, assignment, atol=1e-6)
        totals = matrix @ assignment
        assert np.all(totals >= lower) and np.all(totals <= upper)
        discovered = (assignment == 1) & ~exposed
        assert abs(result.fun + discovered.sum()) < 1e-5
        solves += 1
        if not discovered.any():
            break
        exposed |= discovered
    rows = []
    domains = []
    for r in unknown:
        candidates = [variables[j][1:] for j in by_row[r] if exposed[j]]
        assert candidates
        decks = {lane_id[0] for lane_id, c in candidates}
        sides = {lane_id[1] for lane_id, c in candidates}
        numbers = {c for lane_id, c in candidates}
        rows.append(
            dict(
                PassengerId=ids[r],
                Deck=next(iter(decks)) if len(decks) == 1 else "",
                Side=next(iter(sides)) if len(sides) == 1 else "",
                CabinNumber=next(iter(numbers)) if len(numbers) == 1 else -1,
                exact=len(candidates) == 1 and candidates[0][1] >= 0,
                choices=len(candidates),
            )
        )
        domains.append([(lane_id, int(c)) for lane_id, c in candidates])
    return (
        pd.DataFrame(rows),
        domains,
        dict(
            variables=len(variables),
            possible_variables=int(exposed.sum()),
            conflicting_pairs=len(conflicts),
            integer_programs=solves,
            required_rooms=len(gaps),
        ),
    )


def check_recovery(pred, truth):
    answer = pred.set_index("PassengerId").join(truth.set_index("PassengerId")[["Cabin"]], how="inner")
    parts = answer.Cabin.str.split("/", expand=True)

    def quality(values, reference, valid):
        return dict(correct=int((valid & (values == reference)).sum()), emitted=int(valid.sum()))

    return dict(
        exact=quality(
            answer.Deck + "/" + answer.CabinNumber.astype(str) + "/" + answer.Side, answer.Cabin, answer.exact
        ),
        deck=quality(answer.Deck, parts[0], answer.Deck != ""),
        side=quality(answer.Side, parts[2], answer.Side != ""),
        number=quality(answer.CabinNumber, pd.to_numeric(parts[1]), answer.CabinNumber >= 0),
    )


def main():
    frame = (
        pd.concat(
            [
                pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=["PassengerId", "Cabin", "HomePlanet"])
                for s in ("train", "test")
            ],
            ignore_index=True,
        )
        .sort_values("PassengerId")
        .reset_index(drop=True)
    )
    known = np.flatnonzero(frame.Cabin.notna().to_numpy())
    masks = np.array_split(np.random.default_rng(441).permutation(known)[:1250], 5)
    report = dict(
        method="Exhaustive feasible categorical fields under global integer constraints. Every missing passenger chooses a room, every interior gap has a resident, bookings have one side and at most one cabin per deck, rooms cannot be shared between bookings, and cabin numbers respect manifest order in each lane. Add an unrestricted tail for rooms beyond the last recorded number in each lane. Repeatedly maximize the number of previously unseen passenger-room assignments until the integer optimum is zero. The second specification also restricts each identified home planet to decks with visible examples from that planet.",
        arms={},
    )
    for arm, limit in (("structural", False), ("planet", True)):
        pred, domains, record = complete(frame, limit)
        pred.to_csv(OUT / f"joint_{arm}.csv", index=False)
        (OUT / f"joint_{arm}_domains.json").write_text(
            json.dumps(dict(zip(pred.PassengerId, domains))) + "\n"
        )
        record.update(
            exact=int(pred.exact.sum()),
            deck=int((pred.Deck != "").sum()),
            side=int((pred.Side != "").sum()),
            number=int((pred.CabinNumber >= 0).sum()),
            masked=[],
        )
        for batch in masks:
            masked = frame.copy()
            masked.loc[batch, "Cabin"] = np.nan
            tested, _, _ = complete(masked, limit)
            record["masked"].append(check_recovery(tested, frame.iloc[batch]))
        report["arms"][arm] = record
        print(
            arm,
            record["exact"],
            [(z["exact"]["correct"], z["exact"]["emitted"]) for z in record["masked"]],
            flush=True,
        )
    (REPORT / "joint_reconstruction.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
