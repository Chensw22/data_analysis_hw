"""Estimate nonlinear response curves along honest out-of-bank projection-pursuit directions."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.booking_conformity_ranks_d04.run import readout
from experiments.crossfit_name_effect_d05.run import scores
from experiments.receipt_heterogeneity_d05.evaluate import odds
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "receipt_index_directions_d05"
REPORT = ROOT / "reports" / OUT.name
FEES = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]


def roster(ids):
    x = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{p}.csv", usecols=["PassengerId", "HomePlanet", *FEES])
            for p in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(x.PassengerId, ids)
    v = x[FEES].to_numpy(float)
    eligible = np.isfinite(v).all(1) & (np.nansum(v, axis=1) > 0)
    return v, x.HomePlanet.fillna("?").to_numpy(str), eligible


def teacher(tag, ids, t, q):
    if tag.startswith("alt"):
        src = ART / "independent_booking_partition_d05" / f"fold{int(tag[3:])}.npz"
        with np.load(src) as z:
            np.testing.assert_array_equal(z["t"], t)
            np.testing.assert_array_equal(z["ids"], ids[q])
            p = np.r_[z["train_p"], z["tree"]]
        return p, np.array([sha256(src)])
    return scores(tag, ids, t, q)


def get_rows(tag):
    path = (
        ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        if tag.startswith("alt")
        else ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    )
    with np.load(path) as z:
        return z["t" if tag.startswith("alt") else "train"], z["q"]


def curve(training, values):
    scale = np.std(training, axis=0).clip(0.12)
    loc = np.mean(training, axis=0)
    knots = np.quantile(training, [0.16, 0.4, 0.6, 0.84], axis=0)
    lo, hi = np.quantile(training, [0.01, 0.99], axis=0)
    t = np.clip(values, lo, hi)
    return np.column_stack([(t - loc) / scale, *[(t - k).clip(0) / scale for k in knots]])


def transform(training, x, kind):
    if kind == "log":
        return np.log1p(x)
    out = np.zeros_like(x)
    for j, col in enumerate(training.T):
        positive = np.sort(col[col > 0])
        select = x[:, j] > 0
        if len(positive):
            out[select, j] = (
                np.searchsorted(positive, x[select, j], side="left")
                + np.searchsorted(positive, x[select, j], side="right")
                + 1
            ) / (2 * len(positive) + 1)
    return out


def directions(z, residual):
    r = residual - residual.mean()
    first = z.T @ r
    norm = np.linalg.norm(first)
    first = first / norm if norm > 1e-10 else np.eye(z.shape[1])[0]
    # Work in the exact orthogonal complement of the first moment.
    perpendicular = np.linalg.svd(first[None], full_matrices=True)[2][1:].T
    other = z @ perpendicular
    h = (other.T * r) @ other / len(other)
    val, vectors = np.linalg.eigh(h)
    top = np.argsort(abs(val))[::-1][:2]
    v = perpendicular @ vectors[:, top]
    for j in (0, 1):
        v[:, j] *= np.sign(v[np.argmax(abs(v[:, j])), j])
    result = np.column_stack([first, v])
    np.testing.assert_allclose(result.T @ result, np.eye(3), atol=1e-10)
    return result


def design(v, home, p, y, d, ask, kind, rng):
    true = y[d] - p[d]
    strata = pd.DataFrame(
        dict(
            home=home[d],
            positive=(v[d] > 0).sum(1),
            risk=np.digitize(p[d], np.quantile(p[d], [0.2, 0.4, 0.6, 0.8])),
        )
    )
    null = true.copy()
    for cell in strata.groupby(list(strata), sort=True).indices.values():
        null[cell] = rng.permutation(true[cell])
    x0 = np.column_stack(
        [
            np.ones(len(ask)),
            (v[ask] > 0).astype(float),
            home[ask, None] == np.array(["Earth", "Europa", "Mars"]),
        ]
    )
    axis = np.zeros((len(ask), 25))
    extra = np.zeros((2, len(ask), 15))
    for planet in np.unique(home[ask]):
        actual = np.flatnonzero(home[d] == planet)
        if len(actual) < 70:
            actual = np.arange(len(d))
        rows = d[actual]
        where = np.flatnonzero(home[ask] == planet)
        z = transform(v[rows], v[np.r_[rows, ask[where]]], kind)
        train = z[: len(rows)]
        axis[where] = curve(train, z[len(rows) :])
        center = train.mean(0)
        cov = np.cov(train.T)
        ev, vec = np.linalg.eigh(cov)
        scale = (vec / np.sqrt(ev + 0.05 * max(ev.mean(), 1e-5))) @ vec.T
        white = (z - center) @ scale
        for j, r in enumerate((true, null)):
            coeff = directions(white[: len(rows)], r[actual])
            projections = white @ coeff
            extra[j, where] = curve(projections[: len(rows)], projections[len(rows) :])
    return np.c_[x0, axis], extra


def run(tag, ids, y, v, home, eligible):
    t, q = get_rows(tag)
    scores0, source = teacher(tag, ids, t, q)
    p = np.full(len(ids), np.nan)
    p[np.r_[t, q]] = scores0
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["source"], source)
            assert z["protocol"].item() == proto
        return
    g = ids.astype("U4")
    ix = q[eligible[q]]
    good = t[eligible[t]]
    unique = np.random.default_rng(3915).permutation(np.unique(g[good]))
    banks = [good[np.isin(g[good], groups)] for groups in np.array_split(unique, 2)]
    output = []
    for a, b in (banks, banks[::-1]):
        assert not np.isin(g[a], g[b]).any()
        target = np.r_[b, ix]
        forms = []
        for kind in ("rank", "log"):
            mat, ex = design(v, home, p, y, a, target, kind, np.random.default_rng(9773))
            forms.append(
                [
                    readout(features, odds(p[target]), y[b], len(b))
                    for features in (mat, np.c_[mat, ex[0]], np.c_[mat, ex[1]])
                ]
            )
        output.append(forms)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        ix=ix,
        labels=y[t],
        bank0=banks[0],
        bank1=banks[1],
        source=source,
        protocol=proto,
        p=output,
        teacher=p[q],
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    ids, y, *_ = load_booking_conformity()
    data = roster(ids)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            run(tag, ids, y, *data)
