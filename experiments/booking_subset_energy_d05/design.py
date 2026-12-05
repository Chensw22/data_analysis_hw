"""Permutation-invariant descriptions of candidate transported subsets in one booking."""

from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.budget_edge_density_d05.evaluate import FEES
from scored_context_incumbent import ART

OUT = ART / "booking_subset_energy_d05"
REPORT = ROOT / "reports" / OUT.name


def inputs(ids):
    x = pd.concat(
        [pd.read_csv(ROOT / f"data/official/{part}.csv") for part in ("train", "test")], ignore_index=True
    )
    np.testing.assert_array_equal(x.PassengerId, ids)
    cabin = x.Cabin.str.split("/", expand=True)
    reg = pd.concat(
        [x[["HomePlanet", "Destination", "CryoSleep", "VIP"]].astype("string"), cabin[[0, 2]]], axis=1
    )
    flags = pd.get_dummies(reg.fillna("?"), dtype=float).to_numpy()
    age = x.Age.fillna(-1).to_numpy()
    num = pd.to_numeric(cabin[1]).fillna(-1).to_numpy()
    individual = np.column_stack([flags, age / 50, age < 13, x.Age.isna(), num / 1200, cabin[1].isna()])
    categories = np.column_stack(
        [
            v.fillna("?").to_numpy(str)
            for v in (x.HomePlanet, x.CryoSleep.astype("string"), x.Cabin, x.Name.str.split().str[-1])
        ]
    )
    fees = x[FEES].to_numpy(float)
    return individual, categories, age, fees


def by_size(ids, rows, *, require_complete=False):
    g = ids.astype("U4")
    sizes = pd.Series(g).value_counts()
    members = pd.Series(rows).groupby(g[rows], sort=True).agg(list)
    complete = [v for key, v in members.items() if len(v) == sizes[key]]
    if require_complete:
        assert sum(map(len, complete)) == len(rows)
    groups = {
        n: np.stack([v for v in complete if len(v) == n]) for n in sorted({len(v) for v in complete}) if n > 1
    }
    for n, m in groups.items():
        assert (g[m] == g[m[:, :1]]).all()
    return groups


def receipt_fields(raw):
    fees = np.nan_to_num(raw)
    positive = fees > 0
    sums = fees.sum(2)
    shape = fees / np.maximum(1, sums[:, :, None])
    personal = fees[:, :, [0, 3, 4]].sum(2)
    retail = fees[:, :, [1, 2]].sum(2)
    share = fees / np.maximum(1, fees.sum(1, keepdims=True))
    fields = np.concatenate(
        [
            np.log1p(fees) / 7,
            positive,
            ~np.isfinite(raw),
            shape,
            share,
            np.stack(
                [
                    np.log1p(personal) / 7,
                    np.log1p(retail) / 7,
                    sums / np.maximum(1, sums.sum(1, keepdims=True)),
                    positive.sum(2) / 5,
                ],
                axis=-1,
            ),
        ],
        axis=2,
    )
    return fields, positive, shape


def affinities(values, age, raw, a, b):
    reg = [
        ((values[:, a, c] == values[:, b, c]) & (values[:, a, c] != "?")).astype(float)
        for c in range(values.shape[2])
    ]
    reg.append(np.where((age[:, a] >= 0) & (age[:, b] >= 0), np.exp(-abs(age[:, a] - age[:, b]) / 12), 0))
    fields, use, shape = receipt_fields(raw)
    common = use[:, a] & use[:, b]
    both = (raw[:, a] >= 0) & (raw[:, b] >= 0)
    bill = [
        (np.minimum(shape[:, a], shape[:, b])).sum(-1),
        common.sum(-1) / 5,
        *common.transpose(2, 0, 1),
        *((np.exp(-abs(fields[:, a, :5] - fields[:, b, :5]) * 3) * both).transpose(2, 0, 1)),
    ]
    return np.stack(reg, axis=2), fields, np.stack(bill, axis=2)


def features(rows, parts, permuted, seed):
    individual, cats, age, fees = parts
    count, n = rows.shape
    bits = (np.arange(2**n)[:, None] >> np.arange(n)) & 1
    ix = np.argsort(bits.sum(1), kind="stable")
    states = bits[ix]
    reg = individual[rows]
    raw = fees[rows]
    if permuted:
        order = np.random.default_rng(seed + n).random(rows.shape).argsort(axis=1)
        raw = np.take_along_axis(raw, order[:, :, None], axis=1)
    a, b = np.asarray(list(combinations(range(n), 2))).T
    pair_reg, bill, pair_bill = affinities(cats[rows], age[rows], raw, a, b)
    result = []
    for k in range(1, n):
        s = states[states.sum(1) == k]
        inc = s / k
        exc = (1 - s) / (n - k)
        cut = (s[:, a] != s[:, b]).astype(float)
        win = s[:, a] * s[:, b]
        out = (1 - s[:, a]) * (1 - s[:, b])
        graph = np.stack(
            [
                cut / np.maximum(1, cut.sum(1, keepdims=True)),
                win / np.maximum(1, win.sum(1, keepdims=True)),
                out / np.maximum(1, out.sum(1, keepdims=True)),
            ]
        )

        def describe(x, pairs):
            out = np.einsum("dsp,bpf->bsdf", graph, pairs).reshape(count, len(s), -1)
            return np.concatenate([(inc - exc) @ x, inc @ x, exc @ x, out], axis=2)

        size = np.broadcast_to(np.array([n, k]), (count, len(s), 2))
        r = np.concatenate([size, describe(reg, pair_reg)], axis=2)
        result.append((s, r, describe(bill, pair_bill)))
    return result
