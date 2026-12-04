"""Integrate registration and receipt evidence over jointly feasible room assignments."""

from collections import defaultdict
from itertools import combinations, product
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from scipy.special import softmax
from scipy.sparse.csgraph import connected_components
from scipy.sparse import csr_matrix

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.cabin_slot_matching_d04.joint import complete
from experiments.cabin_slot_matching_d04.matching import OUT, REPORT
from kaggle_workflow import sha256

FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
REG = ["HomePlanet", "CryoSleep", "Destination", "VIP"]
ARMS = ("uniform", "registration", "receipts")


def deck_probabilities(frame, probes):
    ids = frame.PassengerId.str[:4]
    groups = np.random.default_rng(731).permutation(ids.unique())
    fold = ids.map(dict(zip(groups, np.arange(len(groups)) % 5))).to_numpy(int)
    target = frame.Cabin.str[0]
    decks = sorted(target.dropna().unique())
    base = frame[REG].fillna("?").astype(str)
    base["Age"] = frame.Age
    base["PartySize"] = ids.map(ids.value_counts())
    paid = pd.concat([base, np.log1p(frame[FEES])], axis=1)
    trainable = target.notna().to_numpy(copy=True)
    trainable[np.concatenate(probes)] = False
    scores = np.full((len(frame), len(decks), 3), np.nan)
    scores[:, :, 0] = 1.0
    for k in range(5):
        t = np.flatnonzero(trainable & (fold != k))
        q = np.flatnonzero(~trainable & (fold == k))
        assert not set(ids.iloc[t]).intersection(ids.iloc[q])
        for arm, features in enumerate((base, paid), 1):
            model = CatBoostClassifier(
                iterations=180,
                depth=5,
                learning_rate=0.10,
                random_seed=441,
                loss_function="MultiClass",
                thread_count=1,
                verbose=False,
                allow_writing_files=False,
            )
            model.fit(features.iloc[t], target.iloc[t], cat_features=REG)
            pred = np.full((len(q), len(decks)), 1e-6)
            pred[:, [decks.index(c) for c in model.classes_]] += model.predict_proba(features.iloc[q])
            scores[q, :, arm] = pred / pred.sum(axis=1, keepdims=True)
    return scores, decks


def incompatible(a, b, same_party):
    lane, room = a
    other, num = b
    if same_party and (lane[1] != other[1] or (lane[0] == other[0] and room != num)):
        return True
    if lane != other:
        return False
    return (num >= 0 and (room < 0 or num < room)) or (room >= 0 and num == room and not same_party)


def posterior(frame, rows, domains, scores, decks):
    choices = [list(map(tuple, d)) for d in domains]
    booking = frame.PassengerId.str[:4].to_numpy()
    assert np.all(np.diff(rows) > 0)
    uncertain = [j for j, d in enumerate(choices) if len(d) > 1]
    occupied = {(s[0] + s[-1], int(s.split("/")[1])) for s in frame.Cabin.dropna()}
    fixed = {d[0] for d in choices if len(d) == 1}
    needs = defaultdict(set)
    neighbors = set()
    forbids = {}
    for j in uncertain:
        for room in choices[j]:
            if room[1] >= 0 and room not in occupied and room not in fixed:
                needs[room].add(j)
    for candidates in needs.values():
        neighbors.update(combinations(sorted(candidates), 2))
    for j, k in combinations(uncertain, 2):
        same = booking[rows[j]] == booking[rows[k]]
        bad = {
            (a, b)
            for a, left in enumerate(choices[j])
            for b, right in enumerate(choices[k])
            if incompatible(left, right, same)
        }
        if bad:
            neighbors.add((j, k))
            forbids[j, k] = bad
    ii, jj = zip(*neighbors) if neighbors else ([], [])
    graph = csr_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(rows), len(rows)))
    _, component = connected_components(graph, directed=False)
    result = [np.ones((1, 3)) if len(d) == 1 else None for d in choices]
    max_states = 0
    for cc in sorted(set(component[uncertain])):
        group = np.flatnonzero(component == cc).tolist()
        index = {j: i for i, j in enumerate(group)}
        must = [r for r, possible in needs.items() if possible.intersection(group)]
        bad = [(index[j], index[k], prohibited) for (j, k), prohibited in forbids.items() if j in index]
        valid = []
        for state in product(*(range(len(choices[j])) for j in group)):
            if any((state[i], state[l]) in prohibited for i, l, prohibited in bad):
                continue
            used = {choices[j][a] for j, a in zip(group, state)}
            if all(r in used for r in must):
                valid.append(state)
        states = np.asarray(valid, int)
        assert states.ndim == 2
        max_states = max(max_states, len(states))
        logp = np.zeros((len(states), 3))
        for i, j in enumerate(group):
            deck_index = [decks.index(lane[0]) for lane, _ in choices[j]]
            logp += np.log(scores[rows[j], np.asarray(deck_index)[states[:, i]]])
        weights = softmax(logp, axis=0)
        for i, j in enumerate(group):
            result[j] = np.stack([weights[states[:, i] == a].sum(axis=0) for a in range(len(choices[j]))])
            assert (result[j] > 0).all() and np.allclose(result[j].sum(axis=0), 1)
    return result, max_states


def check_two_rooms():
    frame = pd.DataFrame(
        {
            "PassengerId": ["0001_01", "0002_01", "0003_01", "0003_02", "0004_01", "0005_01", "0006_01"],
            "Cabin": ["F/0/P", "G/0/S", None, None, None, "F/2/P", "G/2/S"],
        }
    )
    rows = np.array([2, 3, 4])
    domains = [[("FP", 1), ("GS", 1)]] * 3
    scores = np.ones((len(frame), 2, 3))
    scores[rows, 0, 2] = [0.6, 0.7, 0.8]
    scores[rows, 1, 2] = [0.4, 0.3, 0.2]
    result, count = posterior(frame, rows, domains, scores, ["F", "G"])
    # The pair must travel together, and the third person must occupy the other gap.
    two_in_f = 0.6 * 0.7 * 0.2
    two_in_g = 0.4 * 0.3 * 0.8
    expected = two_in_f / (two_in_f + two_in_g)
    assert count == 2
    np.testing.assert_allclose([r[0, 2] for r in result], [expected, expected, 1 - expected])
    np.testing.assert_allclose([r[0, 0] for r in result], 0.5)


def main():
    check_two_rooms()
    fields = ["PassengerId", "Cabin", "Age", *REG, *FEES]
    frame = (
        pd.concat(
            [pd.read_csv(ROOT / f"data/official/{s}.csv", usecols=fields) for s in ("train", "test")],
            ignore_index=True,
        )
        .sort_values("PassengerId")
        .reset_index(drop=True)
    )
    known = np.flatnonzero(frame.Cabin.notna())
    masks = np.array_split(np.random.default_rng(441).permutation(known)[:1250], 5)
    scores, decks = deck_probabilities(frame, masks)
    natural = frame.Cabin.isna().to_numpy()
    results = []
    for probe in [np.array([], int), *masks]:
        masked = frame.copy()
        masked.loc[probe, "Cabin"] = np.nan
        rows = np.flatnonzero(masked.Cabin.isna())
        if len(probe):
            predicted, domains, _ = complete(masked, True)
            np.testing.assert_array_equal(frame.PassengerId.iloc[rows], predicted.PassengerId)
        else:
            cached = json.loads((OUT / "joint_planet_domains.json").read_text())
            domains = [cached[pid] for pid in frame.PassengerId.iloc[rows]]
        weights, largest = posterior(masked, rows, domains, scores, decks)
        if not len(probe):
            real = {
                pid: [
                    {"lane": l, "room": int(c), **dict(zip(ARMS, w.tolist()))} for (l, c), w in zip(d, mass)
                ]
                for pid, d, mass in zip(frame.PassengerId.iloc[rows], domains, weights)
            }
            (OUT / "room_posterior.json").write_text(json.dumps(real) + "\n")
            continue
        maxima = {}
        for cabin in masked.Cabin.dropna().unique():
            d, n, s = cabin.split("/")
            maxima[d + s] = max(maxima.get(d + s, -1), int(n))
        batch = {a: {"correct": 0, "mass_loss": 0.0} for a in ARMS}
        eligible = 0
        for j, r in enumerate(rows):
            if natural[r]:
                continue
            d, n, s = frame.Cabin.iloc[r].split("/")
            real = (d + s, int(n) if int(n) <= maxima[d + s] else -1)
            options = list(map(tuple, domains[j]))
            ix = options.index(real)
            if len(options) == 1:
                continue
            eligible += 1
            for a, arm in enumerate(ARMS):
                p = weights[j][:, a]
                batch[arm]["correct"] += int(np.argmax(p) == ix)
                batch[arm]["mass_loss"] -= float(np.log(p[ix]))
        results.append(dict(ambiguous=eligible, largest_component_assignments=largest, results=batch))
    total = sum(x["ambiguous"] for x in results)
    pooled = {
        a: dict(
            correct=sum(x["results"][a]["correct"] for x in results),
            log_loss=sum(x["results"][a]["mass_loss"] for x in results) / total,
        )
        for a in ARMS
    }
    report = dict(
        arms=list(ARMS),
        ambiguous_masked=total,
        pooled=pooled,
        batches=results,
        method="Evaluate the whole set of feasible joint completions in each connected group of uncertain passengers. Compare equal weight per feasible assignment to products of individual deck probabilities from registration only or registration and five service bills. The artificial probes are absent from every deck fit; all deck predictions also hold out the passenger's entire booking. The exact-room metric groups unobserved terminal numbers into their feasible lane tail. Score only ambiguous artificial probes. Equal masses use the original ordered room index for ties.",
        posterior_sha256=sha256(OUT / "room_posterior.json"),
    )
    (REPORT / "receipt_posterior.json").write_text(json.dumps(report, indent=2) + "\n")
    print(total, pooled)


if __name__ == "__main__":
    main()
