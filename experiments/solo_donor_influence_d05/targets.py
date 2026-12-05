"""Exchange fractional source targets at fixed class mass using held singleton gradients."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.catboost_single_missing_d03.run import SETTINGS
from experiments.solo_donor_influence_d05.worker import (
    OUT,
    REPORT,
    direction,
    encode,
    featuremap,
    load_manifest,
    CATEGORIES,
    sha256,
)


def adjustments(label, src, base, projection, strata, place, rng):
    sign = 1 - 2 * label[src]
    favorable = np.maximum(-sign * projection, 0.0)
    magnitude = 0.25 * np.tanh(favorable / np.sqrt(np.mean(projection**2)))
    for cell in strata:
        subsets = [cell[label[src[cell]] == c] for c in (0, 1)]
        amounts = [base[src[ii]] @ magnitude[ii] for ii in subsets]
        for ii, n in zip(subsets, amounts):
            if n > 0:
                magnitude[ii] *= min(amounts) / n
    soft_delta = sign * magnitude
    fake = soft_delta.copy()
    for cell in place.groupby(list(place), sort=True).indices.values():
        fake[cell] = rng.permutation(soft_delta[cell])
    return soft_delta, fake


def run(tag, replica=False):
    srcfile = OUT / f"{tag}.npz"
    x, y, g, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    with np.load(srcfile) as z:
        t, q, ix = z["t"], z["q"], z["active"]
        src = z["source"]
        parts = [z["guide_a"], z["guide_b"]]
        stored = z["influences"]
        np.testing.assert_array_equal(z["ids"], ids[ix])
        np.testing.assert_array_equal(z["labels"], y[t])
    assert not np.intersect1d(g[t], g[q]).size
    if replica:
        solo_rows = np.sort(np.r_[parts[0], parts[1]])
        parts = np.array_split(np.random.default_rng(9599).permutation(solo_rows), 2)
    assert not np.intersect1d(parts[0], parts[1]).size
    raw = x.iloc[t]
    label = y[t]

    def masses(s):
        w = 1 / size[t]
        for c in (0, 1):
            use = src[label[src] == c]
            w[use] *= (label[s] == c).sum() / w[use].sum()
        return w

    solo = np.r_[parts[0], parts[1]]
    base = masses(solo)

    def outcome(target):
        clf = CatBoostClassifier(**(SETTINGS | dict(loss_function="CrossEntropy")))
        clf.fit(raw, target, sample_weight=base, cat_features=[c for c in raw if c in CATEGORIES])
        return clf.predict_proba(x.iloc[ix])[:, 1]

    scores = [outcome(label.astype(float))]
    cells = pd.DataFrame(dict(home=raw.HomePlanet.to_numpy()[src], sleep=raw.CryoSleep.to_numpy()[src]))
    strata = cells.groupby(list(cells), sort=True).indices.values()
    place = cells.assign(label=label[src], size=size[t[src]])
    rng = np.random.default_rng(2809)
    masses_moved = []
    derivatives = []
    for k, guide in enumerate(parts):
        background = parts[1 - k]
        learn = np.sort(np.r_[src, background])
        v = featuremap(encode(raw, learn), learn, 411)
        phi = np.column_stack([np.ones(len(v)), v])
        influence, _, _, projection = direction(phi, label, masses(background), src, guide, learn)
        if not replica:
            np.testing.assert_allclose(influence, stored[k], atol=1e-12, rtol=1e-8)
        soft_delta, fake = adjustments(label, src, base, projection, strata, place, rng)
        for delta in (soft_delta, fake):
            for cell in strata:
                assert abs(base[src[cell]] @ delta[cell]) < 1e-9
            target = label.astype(float)
            target[src] += delta
            assert 0 <= target.min() <= target.max() <= 1
            scores.append(outcome(target))
        gtrue = base[src] @ (projection * soft_delta)
        gnull = base[src] @ (projection * fake)
        assert gtrue < 0
        masses_moved.append(float(base[src] @ abs(soft_delta) / 2))
        derivatives.append([gtrue, gnull])
    if replica:
        with np.load(OUT / f"{tag}_target.npz") as z:
            np.testing.assert_allclose(scores[0], z["scores"][0], atol=1e-12, rtol=0)
    name = "replica" if replica else "target"
    dest = OUT / f"{tag}_{name}.npz"
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=label,
        scores=scores,
        mass=masses_moved,
        derivatives=derivatives,
        source=sha256(srcfile),
        guide_a=parts[0],
        guide_b=parts[1],
        protocol=sha256(REPORT / f"{name}_protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for tag in (k for k in sys.argv[1:] if k != "--replica"):
            run(tag, replica="--replica" in sys.argv)
