"""Match only passengers evaluated in the same query fold when pooling cabin-number variation."""

import itertools
import json

import numpy as np
from scipy.special import logit, expit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import linear_location as lin
from experiments.local_d15.linear_location import cv

ARMS = ("port", "starboard", "half", "age_band", "pool_final")


def groups(df):
    assert "Transported" not in df
    return df.groupby(list(df), dropna=False, observed=True).ngroup().to_numpy()


def collisions(code, y):
    a, b = (np.bincount(code, weights=w) for w in [y, 1 - y])
    both = (a > 0) & (b > 0)
    return dict(
        groups=len(a),
        conflicting=int(both.sum()),
        rows=int((a + b)[both].sum()),
        unavoidable_if_constant=int(np.minimum(a, b).sum()),
    )


def matchups(df, g, y, side, folds, ranked, final):
    pairs = [
        (i, j)
        for r in df.groupby(list(df), dropna=False, observed=True).indices.values()
        for i, j in itertools.combinations(r, 2)
        if g[i] != g[j] and y[i] != y[j]
    ]
    i, j = np.array(pairs).T
    joint = folds[:, i] == folds[:, j]

    def score(mask):
        use = mask[i] & mask[j] & joint.any(0)

        def wins(pred):
            gap = ((pred[:, i] - pred[:, j]) * joint).sum(0)
            signed = (gap * (y[i] - y[j]))[use]
            return float((signed > 0).sum() + 0.5 * (signed == 0).sum())

        return dict(n=int(use.sum()), ranked=wins(ranked), final=wins(final))

    return {name: score(m) for name, m in side.items()}


def pool(code, f, p):
    _, idx, counts = np.unique(np.c_[code, f], axis=0, return_inverse=True, return_counts=True)
    return (np.bincount(idx, weights=p) / counts)[idx]


def adjust(p, initial, f, code, coarse, side):
    out = np.tile(p, (len(ARMS), 1))
    for h, name in enumerate(ARMS):
        use = side["starboard" if name == "starboard" else "port"]
        start = p[use] if name == "pool_final" else initial[use]
        group = coarse if name == "age_band" else code
        center = pool(group[use], f[use], start)
        step = (logit(center) - logit(start)) * (0.5 if name == "half" else 1.0)
        out[h, use] = np.where(step == 0, p[use], expit(logit(p[use]) + step))
    return out


def panels(y, g, ids, base):
    for name, f, p in lin.panels(y, g, ids, base):
        if name == "sixfold":
            with np.load(cv.OUT / "replay.npz") as data:
                cv.equal(f, data["fold"])
                r = data["ranked"]
        else:
            check, _, refs = cv.up.late_transfer.inputs(name, ids, g, len(y))
            cv.equal(check, f)
            r = refs["ranked"]
        yield name, f, p, r


def run():
    x, y, g, ids, base = cv.at.inputs()
    n = len(y)
    raw = x.iloc[:n]
    df = raw.drop(columns="CabinNumber")
    code = groups(df)
    band = np.digitize(df.Age.fillna(-1).to_numpy(float), [0, 1, 5, 13, 18, *range(25, 80, 5), 80])
    coarse = groups(df.assign(Age=band))
    region = (cv.at.profiles(x, g)[0][:n] == 4) & raw.Deck.eq("G").fillna(False).to_numpy(bool)
    side = {
        name: region & raw.Side.eq(s).fillna(False).to_numpy(bool)
        for name, s in zip(("port", "starboard"), "PS")
    }
    rows = np.flatnonzero(region)
    folds, ranked, final, parts = [], [], [], []
    touched = []
    for name, f, p, r in panels(y, g, ids, base):
        out = adjust(p, r, f, code, coarse, side)
        folds.append(f)
        ranked.append(r)
        final.append(p)
        parts.append((p[rows], out[:, rows]))
        touched.append((out != p).sum(1).tolist())
    counts = dict(standard=collisions(code, y), with_cabin=collisions(groups(raw), y))
    pairs = matchups(df, g, y, side, *map(np.stack, [folds, ranked, final]))
    print(counts, pairs)

    def measure(parts):
        return cv.up.sleep_propensity.assess(y[rows], g[rows], parts, ARMS)

    first, ok = measure(parts[:-1])
    last, _ = measure(parts[-1:])
    result = dict(
        protocol="1dabe264",
        panels=[*cv.up.PANELS, "sixfold"],
        arms=ARMS,
        bounds=counts,
        matched_pairs=pairs,
        touched=touched,
        previous=first,
        sixfold=last,
        order=["mean", "lower", "upper"],
        advance=bool(ok and all(last["port"][m][0] > 0 for m in ("net", "log_gain"))),
        limits="Feature matches are exploratory. Pairs can share passengers. Bounds apply to functions of specified inputs only.",
    )
    (cv.REPORT / "matched_cabins.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
