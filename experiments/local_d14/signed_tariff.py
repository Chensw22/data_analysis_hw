"""Does a signed offset from historical ticket prices predict Mars outcomes after age and deck?"""

import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import (
    booking3,
    booking3_eval,
    extra_transfer,
    late_stable,
    latent_price,
    second_fares,
)
from experiments.local_d14.evaluate import compare
from experiments.local_d14.roster_contrasts import FEES, REPORT, odds

NAMES = ("signed", "discount")


def match(x, logarithmic):
    fees = x[FEES].to_numpy(float)
    bill = fees.sum(1) + 0.5 * (fees > 0).sum(1)
    rows = np.flatnonzero(
        x.HomePlanet.eq("Mars").fillna(False).to_numpy() & x.Age.notna().to_numpy() & (bill > 0)
    )
    fares = second_fares.levels()
    if logarithmic:
        scales = np.exp(np.array([0, -0.0939])[:, None] + np.array([-0.00785, 0, 0.00785]))
    else:
        scales = np.array([1, 0.91])[:, None] * np.array([0.992, 1, 1.008])
    gap = abs(bill[rows, None] - (fares[:, None] * scales.ravel()).ravel())
    first, second = np.partition(gap, 1, axis=1)[:, :2].T
    keep = (first <= 1.3) & (second > 2)
    rows = rows[keep]
    code, offset = np.divmod(gap[keep].argmin(1), 6)
    young = x.Age.to_numpy()[rows] < 25
    deck = np.unique(x.Deck.fillna("?").to_numpy()[rows], return_inverse=True)[1]
    cell = 2 * deck + young
    centered = np.zeros((2, len(x)))
    signed = offset % 3 - 1
    for column, raw in zip(centered, (signed, offset // 3), strict=True):
        mean = np.bincount(cell, weights=raw) / np.maximum(1, np.bincount(cell))
        column[rows] = raw - mean[cell]
    major = np.isin(fares[code], [1050, 1300, 2600])
    groups = dict(common=rows[major], other=rows[~major])
    return centered, groups, rows, signed, young


def teachers(key, x, y, g, ids, fold):
    if key != "new":
        yield from latent_price.inner(g, len(y), ids, key)
        return
    design = np.c_[
        booking3_eval.inputs(x, g)[0], x.CabinNumber.to_numpy(), x.Side.eq("S").fillna(False).to_numpy(float)
    ]
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        pred = booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
        yield t, q, pred


def fit(z, t, labels, teacher, q):
    assert labels.shape == teacher.shape == t.shape
    assert np.all((teacher > 0) & (teacher < 1))
    slope = (z[:, t] @ (labels - teacher)) / (8 + z[:, t] ** 2 @ (teacher * (1 - teacher)))
    return slope, slope[:, None] * z[:, q]


def references(key, x, y, g, ids):
    n = len(y)
    if key == "full":
        official, p = late_stable.scored()
        np.testing.assert_array_equal(ids[n:], official)
        return np.zeros(len(ids) - n, int), {"official": p}
    f, raw, stages, refs = extra_transfer.source(key, x, y, g, ids)
    inner = extra_transfer.refits(None, key, x, y, g, ids, f, raw)
    matched = extra_transfer.decisions(f, stages, inner, refs["ranked"])[0]
    return f, dict(ranked=refs["ranked"], food_density=stages[-1], matched=matched)


def check(y, base, z, delta, groups, f):
    out = compare(y, base, delta, np.arange(len(y)))
    out["by_fold"] = [compare(y, base, delta, np.flatnonzero(f == k))["net"] for k in np.unique(f)]
    for name, i in groups.items():
        q = i[i < len(y)]
        out[name] = dict(
            rows=len(q), gradient=round(float(z[q] @ (y[q] - base[q])), 4), **compare(y, base, delta, q)
        )
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    n = len(y)
    result = dict(
        protocol="e5e13a7",
        reference="59849904 on test only. Matched is a proxy with ranked as its starting point.",
        variants={},
    )
    designs = {k: match(x, logarithmic=k == "log") for k in ("linear", "log")}
    for key, (z, groups, rows, signed, young) in designs.items():
        counts = {}
        for label, split in (("train", rows < n), ("test", rows >= n)):
            counts[label] = [
                dict(
                    total=int(np.sum(split & (signed == h))),
                    under25=int(np.sum(split & young & (signed == h))),
                )
                for h in (-1, 0, 1)
            ]
        result["variants"][key] = dict(counts=counts, panels={})
    for key in (*extra_transfer.KEYS, "full"):
        f, refs = references(key, x, y, g, ids)
        bank = list(teachers(key, x, y, g, ids, f))
        for i, (t, q, teacher) in enumerate(bank):
            assert not np.intersect1d(g[t], g[q]).size
            np.testing.assert_array_equal(q, np.flatnonzero(f == i) + (n if key == "full" else 0))
            np.testing.assert_array_equal(t, np.arange(n) if key == "full" else np.flatnonzero(f != i))
        for variant, (z, groups, *_) in designs.items():
            block = result["variants"][variant]["panels"][key] = {}
            pred = np.full_like(z, np.nan)
            slopes = []
            for t, q, teacher in bank:
                slope, pred[:, q] = fit(z, t, y[t], teacher, q)
                slopes.append(slope)
            delta = pred[:, n:] if key == "full" else pred[:, :n]
            assert np.isfinite(delta).all()
            for j, name in enumerate(NAMES):
                info = block[name] = dict(slopes=np.array(slopes)[:, j].round(6).tolist())
                if key == "full":
                    p = refs["official"]
                    changed = (odds(p) + delta[j] >= 0) != (p >= 0.5)
                    info.update(changed=int(changed.sum()), up=int(np.sum(changed & (p < 0.5))))
                    print(key, variant, name, info)
                else:
                    for ref, base in refs.items():
                        info[ref] = check(y, base, z[j], delta[j], groups, f)
                    print(
                        key, variant, name, [(info[r]["net"], info[r]["log_gain"]) for r in refs], flush=True
                    )
    (REPORT / "signed_tariff.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
