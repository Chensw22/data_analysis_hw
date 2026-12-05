"""Estimate solo/group density ratios out of booking and fit transported outcome models."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.model_selection import GroupKFold
from experiments.lightpfn_d02.run import load_manifest
from experiments.catboost_single_missing_d03.run import SETTINGS, CATEGORIES
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "solo_domain_transport_d05"
PROTO = ROOT / "reports" / OUT.name / "protocol.json"


def fit(x, y, w, iterations, *, multi=False):
    cfg = SETTINGS | dict(iterations=iterations, loss_function="MultiClass" if multi else "Logloss")
    model = CatBoostClassifier(**cfg)
    model.fit(x, y, sample_weight=w, cat_features=[c for c in x if c in CATEGORIES])
    np.testing.assert_array_equal(model.classes_, np.arange(4 if multi else 2))
    return model


def weights(x, y, size, g):
    solo = size == 1
    prior = 1 / size
    folds = np.full(len(y), -1)
    cv = list(GroupKFold(3, shuffle=True, random_state=825).split(x, groups=g))
    for k, (tr, va) in enumerate(cv):
        folds[va] = k
        assert not np.intersect1d(g[tr], g[va]).size
    assert (folds >= 0).all()
    # Shuffling inside each validation partition prevents transfer of a held label into its own fitted discriminator.
    cells = pd.DataFrame(
        dict(fold=folds, domain=solo, home=x.HomePlanet.to_numpy(), sleep=x.CryoSleep.to_numpy())
    )
    fake = y.copy()
    rng = np.random.default_rng(1947)
    for ix in cells.groupby(list(cells), sort=True).indices.values():
        fake[ix] = rng.permutation(y[ix])
    ratios = np.full((5, len(y)), np.nan)
    for tr, va in cv:
        pp = fit(x.iloc[tr], solo[tr], prior[tr], 180).predict_proba(x.iloc[va])
        ratios[0, va] = pp[:, 1] / pp[:, 0]
        for arm, label in enumerate((y, fake)):
            xx = x.assign(ObservedOutcome=label)
            direct = fit(xx.iloc[tr], solo[tr], prior[tr], 180).predict_proba(xx.iloc[va])
            joint = fit(x.iloc[tr], (2 * solo + label)[tr], prior[tr], 180, multi=True).predict_proba(
                x.iloc[va]
            )
            ratios[1 + arm * 2, va] = direct[:, 1] / direct[:, 0]
            ratios[2 + arm * 2, va] = (
                joint[np.arange(len(va)), 2 + label[va]] / joint[np.arange(len(va)), label[va]]
            )
    assert np.isfinite(ratios).all() and ratios.min() > 0
    w = prior * np.clip(ratios, 1 / 8, 8)
    w[:, solo] = 1
    for c in (0, 1):
        m = (~solo) & (y == c)
        count = int((solo & (y == c)).sum())
        w[:, m] *= count / w[:, m].sum(1)[:, None]
        np.testing.assert_allclose(w[:, m].sum(1), count, atol=1e-8)
    return w, ratios, folds


def run(tag):
    x, y, g, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    assert not np.intersect1d(g[t], g[q]).size
    ix = q[size[q] == 1]
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["protocol"].item() == sha256(PROTO)
            for key, val in (("t", t), ("q", q), ("active", ix), ("ids", ids[ix]), ("labels", y[t])):
                np.testing.assert_array_equal(z[key], val)
        return
    w, ratio, inner = weights(x.iloc[t], y[t], size[t], g[t])
    scores = np.stack([fit(x.iloc[t], y[t], v, 450).predict_proba(x.iloc[ix])[:, 1] for v in w])
    assert np.isfinite(scores).all()
    temp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        temp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=y[t],
        inner=inner,
        weights=w,
        ratios=ratio,
        scores=scores,
        protocol=sha256(PROTO),
    )
    temp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for tag in sys.argv[1:]:
        run(tag)
