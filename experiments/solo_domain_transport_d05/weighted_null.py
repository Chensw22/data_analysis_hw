"""Permute domain status at exact inverse-booking mass within each conditioning cell."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.solo_domain_transport_d05.worker import OUT, fit, CATEGORIES, load_manifest, sha256

PROTO = ROOT / "reports" / OUT.name / "weighted_null_protocol.json"


def rotate(w, solo, rng):
    if np.all(solo == solo[0]):
        return w * solo
    order = rng.permutation(len(w))
    widths = w[order]
    state = solo[order]
    edges = np.r_[0.0, np.cumsum(widths)]
    total = edges[-1]
    positive = np.r_[0.0, np.cumsum(widths * state)]

    def cumulative(x):
        periods = np.floor(x / total)
        rest = x - periods * total
        i = np.searchsorted(edges[1:], rest, side="right").clip(0, len(w) - 1)
        return periods * positive[-1] + positive[i] + (rest - edges[i]) * state[i]

    offset = rng.uniform(0, total)
    mass = np.empty_like(w)
    mass[order] = np.diff(cumulative(edges + offset))
    np.testing.assert_allclose(mass.sum(), w @ solo, atol=1e-9)
    assert (mass >= -1e-10).all() and (mass <= w + 1e-10).all()
    mass = np.where(mass < 1e-10, 0, np.where(w - mass < 1e-10, w, mass))
    np.testing.assert_allclose(mass.sum(), w @ solo, atol=1e-9)
    return mass


def run(tag):
    x, y, groups, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    source = OUT / f"{tag}_condition.npz"
    with np.load(source) as z:
        t, q, ix = z["t"], z["q"], z["active"]
        ref = [z[k][0] for k in ("controlled", "domain", "joint")]
        np.testing.assert_array_equal(z["ids"], ids[ix])
    assert not np.intersect1d(groups[t], groups[q]).size
    dest = OUT / f"{tag}_weighted_null.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["source"].item() == sha256(source)
        return
    ask = x.iloc[ix]
    train = x.iloc[t]
    w = 1 / size[t]
    s = (size[t] == 1).astype(int)
    rng = np.random.default_rng(1951)
    alloc = np.empty(len(t))
    strata = pd.DataFrame(dict(y=y[t], home=train.HomePlanet.to_numpy(), sleep=train.CryoSleep.to_numpy()))
    cells = strata.groupby(list(strata), sort=True).indices
    for rows in cells.values():
        alloc[rows] = rotate(w[rows], s[rows], rng)
    delta = []
    for arm, mass in enumerate((w * s, alloc)):
        ww = np.column_stack([w - mass, mass])
        np.testing.assert_allclose(ww.sum(1), w, atol=1e-10)
        row, z = np.where(ww > 0)
        raw = train.iloc[row]
        weight = ww[row, z]
        clf = fit(raw.assign(BookingIsSolo=z), y[t[row]], weight, 450)
        controlled = clf.predict_proba(ask.assign(BookingIsSolo=1))[:, 1]
        clf = fit(raw.assign(ObservedOutcome=y[t[row]]), z, weight, 450)
        domain = np.stack([clf.predict_proba(ask.assign(ObservedOutcome=c))[:, 1] for c in (0, 1)])
        clf = fit(raw, 2 * z + y[t[row]], weight, 450, multi=True)
        joint = clf.predict_proba(ask)
        if arm == 0:
            for a, b in zip(ref, (controlled, domain, joint), strict=True):
                np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
                delta.append(float(np.max(abs(a - b))))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=y[t],
        mass=alloc,
        weights=w,
        genuine_error=delta,
        controlled=controlled,
        domain=domain,
        joint=joint,
        source=sha256(source),
        protocol=sha256(PROTO),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
