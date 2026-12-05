"""Average mass-preserving fractional donor targets before fitting a nonlinear outcome model."""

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
    load_manifest,
    encode,
    featuremap,
    direction,
    CATEGORIES,
    sha256,
)
from experiments.solo_donor_influence_d05.targets import adjustments


def run(tag):
    x, y, g, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    srcfile = OUT / f"{tag}_target.npz"
    with np.load(srcfile) as z:
        t, q, ix = z["t"], z["q"], z["active"]
        np.testing.assert_array_equal(ids[ix], z["ids"])
        np.testing.assert_array_equal(y[t], z["labels"])
        hard = z["scores"][0]
    dest = OUT / f"{tag}_pooled.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(srcfile)
            assert z["protocol"].item() == sha256(REPORT / "pooled_protocol.json")
        return
    assert not np.intersect1d(g[t], g[q]).size
    src = np.flatnonzero(size[t] > 1)
    solo = np.flatnonzero(size[t] == 1)
    label = y[t]
    raw = x.iloc[t]
    cells = pd.DataFrame(dict(home=raw.HomePlanet.to_numpy()[src], sleep=raw.CryoSleep.to_numpy()[src]))
    strata = cells.groupby(list(cells), sort=True).indices.values()
    place = cells.assign(label=label[src], size=size[t[src]])

    def masses(s):
        w = 1 / size[t]
        for c in (0, 1):
            use = src[label[src] == c]
            w[use] *= (label[s] == c).sum() / w[use].sum()
        return w

    base = masses(solo)
    seeds = [(2791, 6067, 7369, 10531), (3761, 5077, 8231, 12751)]
    banks = []
    diagnostics = []
    for bank in seeds:
        deltas = []
        for seed in bank:
            rng = np.random.default_rng(seed)
            parts = np.array_split(rng.permutation(solo), 2)
            for k, guide in enumerate(parts):
                background = parts[1 - k]
                learn = np.sort(np.r_[src, background])
                assert not np.intersect1d(g[t[guide]], g[t[learn]]).size
                feat = featuremap(encode(raw, learn), learn, 411)
                phi = np.column_stack([np.ones(len(t)), feat])
                _, _, check, proj = direction(phi, label, masses(background), src, guide, learn)
                deltas.append(adjustments(label, src, base, proj, strata, place, rng))
                diagnostics.append(check)
        banks.append(np.mean(deltas, axis=0))
    targets = []
    scores = []
    for bank in (np.mean(banks, axis=0), *banks):
        outputs = []
        for d in bank:
            for cell in strata:
                assert abs(base[src[cell]] @ d[cell]) < 1e-9
            v = label.astype(float)
            v[src] += d
            assert 0 <= v.min() <= v.max() <= 1
            clf = CatBoostClassifier(**(SETTINGS | dict(loss_function="CrossEntropy")))
            clf.fit(raw, v, sample_weight=base, cat_features=[c for c in raw if c in CATEGORIES])
            outputs.append(clf.predict_proba(x.iloc[ix])[:, 1])
        scores.append(outputs)
        targets.append(bank)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=label,
        baseline=hard,
        target_delta=targets,
        source_rows=src,
        scores=scores,
        finite_differences=diagnostics,
        seeds=seeds,
        source=sha256(srcfile),
        protocol=sha256(REPORT / "pooled_protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag)
