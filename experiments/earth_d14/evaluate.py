"""Transfer Earth-only fee symmetries into three booking-separated references.

Two references on the same four-fold set of predictions test
sensitivity to the strength of the model used for comparison. The actual
leaderboard training history and every validation panel have been reused.
"""

import numpy as np
import pandas as pd
from scipy.special import expit

from experiments.earth_d14.worker import TAGS, OUT, SWAPS, WEIGHT, load_manifest, split, paying
from experiments.local_d14.evaluate import ART, odds, compare
from experiments.local_d14.shortlist import archive
from experiments.zone_d14.run import data
from experiments.zone_d14.paid import fresh


def views(tag, seed, members, ids, g, y, use):
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    t, q = t[use[t]], q[use[q]]
    if len(t) > 2048:
        t = np.sort(np.random.default_rng(seed).choice(t, 2048, replace=False))
    with np.load(OUT / f"{tag}_{members}_{seed}.npz") as z:
        for k, v in dict(
            q=q, ids=ids[q], support=t, labels=y[t], weights=WEIGHT, seed=seed, members=members
        ).items():
            np.testing.assert_array_equal(z[k], v)
        p = np.stack([z[k] for k in SWAPS])
        assert p.shape == (len(SWAPS), len(q)) and np.isfinite(p).all()
    return q, odds(p)


def proposals(pred, base):
    raw, retail, leisure, both, room_spa, room_vr, cross = pred
    mean = (retail + leisure + both + raw) * 0.25
    gaps = dict(
        specialist=raw - odds(base),
        average=mean - odds(base),
        retail=(retail - raw) * 0.5,
        leisure=(leisure - raw) * 0.5,
        joint=mean - raw,
        room=(room_spa + room_vr - 2 * raw) / 3,
        cross_control=(cross - raw) * 0.5,
    )
    # Respect symmetry only when the specialist also favors the shift.
    for name in ("retail", "leisure", "joint"):
        u, v = gaps[name], gaps["specialist"]
        gaps[name + "_aligned"] = np.where(u * v > 0, np.sign(u) * np.minimum(abs(u), abs(v)), 0.0)
    return {k: 0.5 * v for k, v in gaps.items()}


def setup():
    ids, g, y, _, bases, panels = data()
    n = len(y)
    frame, truth, groups, check = load_manifest()
    for a, b in [(truth, y), (groups, g), (ids, check)]:
        np.testing.assert_array_equal(a, b)
    use = paying(frame)
    weak, _, regional, folds = fresh()
    refs = {k: v[:n] for k, v in bases.items()}
    refs["fresh"] = weak
    refs["strong"] = expit(0.4 * odds(weak) + 0.6 * odds(regional))
    refs["test"] = bases["fold"][n:]
    splits = {k: [panels[f"{k}{i}"][0] for i in range(5)] for k in ["fold", "alt"]}
    splits.update(fresh=folds, strong=folds)
    return ids, g, y, use, refs, splits


def predictions(s, seed, members):
    ids, g, y, use, refs, splits = s
    n = len(y)
    result = {k: np.full((len(SWAPS), len(v)), np.nan) for k, v in refs.items() if k != "strong"}
    for tag in TAGS:
        q, p = views(tag, seed, members, ids, g, y, use)
        key = tag[:-1] if tag != "full" else "test"
        idx = q if key != "test" else q - n
        assert np.isnan(result[key][:, idx]).all()
        result[key][:, idx] = p
    result["strong"] = result["fresh"]
    for k, p in result.items():
        eligible = use[n:] if k == "test" else use[:n]
        needed = eligible & np.isfinite(refs[k])
        np.testing.assert_array_equal(np.isfinite(p).all(0), needed)
    return result


def assess(s, pred):
    ids, g, y, use, refs, splits = s
    n = len(y)
    common = np.logical_and.reduce([((refs[k] >= 0.5) != y) for k in ("fold", "alt", "fresh")]) & np.isfinite(
        refs["fold"]
    )
    assert common.sum() == 1048
    past = archive(ids[n:])
    first14 = sorted(file for file in (ART / "local_d14/shortlist").glob("*.csv") if int(file.name[:2]) <= 14)
    assert len(first14) == 14
    base = refs["test"]
    seen = np.zeros(len(base), bool)
    for file in first14:
        table = pd.read_csv(file)
        np.testing.assert_array_equal(table.PassengerId, ids[n:])
        v = table.Transported.to_numpy()
        past[file.stem] = v
        seen |= v != (base >= 0.5)
    assert seen.sum() == 89
    shifts = {}
    for k, p in pred.items():
        q = np.flatnonzero(np.isfinite(p[0]))
        for name, d in proposals(p[:, q], refs[k][q]).items():
            val = np.zeros(len(refs[k]))
            val[q] = d
            shifts.setdefault(name, {})[k] = val
    result = {}
    for name, change in shifts.items():
        row = {}
        for k, folds in splits.items():
            p = refs[k]
            eligible = np.flatnonzero(use[:n] & np.isfinite(p))
            r = compare(y, p, change[k], eligible)
            r["by_fold"] = [compare(y, p, change[k], q)["net"] for q in folds]
            assert sum(r["by_fold"]) == r["net"]
            row[k] = r
        row["shared_repaired"] = compare(y, refs["fold"], change["fold"], np.flatnonzero(common))["fixed"]
        proposed = odds(base) + change["test"] >= 0
        edits = proposed != (base >= 0.5)
        row["changed"] = int(edits.sum())
        row["new"] = int((edits & ~seen).sum())
        row["duplicate"] = any(np.array_equal(proposed, v) for v in past.values())
        row["keep"] = bool(
            name != "cross_control"
            and row["new"]
            and not row["duplicate"]
            and all(row[k]["net"] > 0 and row[k]["log_gain"] > 0 for k in splits)
        )
        result[name] = row
        print(
            name,
            [(row[k]["net"], row[k]["log_gain"]) for k in splits],
            row["shared_repaired"],
            row["new"],
            row["keep"],
        )
    return result, shifts
