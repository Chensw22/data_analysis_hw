"""Condition passenger outcome on observed travel domain through three factorizations."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.solo_domain_transport_d05.worker import ART, OUT, fit, CATEGORIES, load_manifest, sha256

PROTO = ROOT / "reports" / OUT.name / "conditioning_protocol.json"


def run(tag):
    x, y, groups, ids = load_manifest()
    size = x.pop("BookingSize").to_numpy(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("__MISSING__").astype(str)
    with np.load(ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz") as z:
        t, q = z["train"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    assert not np.intersect1d(groups[t], groups[q]).size
    ix = q[size[q] == 1]
    dest = OUT / f"{tag}_condition.npz"
    if dest.exists():
        with np.load(dest) as z:
            assert z["protocol"].item() == sha256(PROTO)
            np.testing.assert_array_equal(z["ids"], ids[ix])
            np.testing.assert_array_equal(z["labels"], y[t])
        return
    train = x.iloc[t]
    ask = x.iloc[ix]
    w = 1 / size[t]
    real = (size[t] == 1).astype(int)
    rng = np.random.default_rng(1947)
    fake = real.copy()
    cells = pd.DataFrame(
        dict(target=y[t], home=train.HomePlanet.to_numpy(), sleep=train.CryoSleep.to_numpy())
    )
    for pos in cells.groupby(list(cells), sort=True).indices.values():
        fake[pos] = rng.permutation(real[pos])
    base = fit(train, y[t], w, 450).predict_proba(ask)[:, 1]
    controlled, domain, joint = [], [], []
    for status in (real, fake):
        clf = fit(train.assign(BookingIsSolo=status), y[t], w, 450)
        controlled.append(clf.predict_proba(ask.assign(BookingIsSolo=1))[:, 1])
        clf = fit(train.assign(ObservedOutcome=y[t]), status, w, 450)
        domain.append([clf.predict_proba(ask.assign(ObservedOutcome=c))[:, 1] for c in (0, 1)])
        clf = fit(train, 2 * status + y[t], w, 450, multi=True)
        joint.append(clf.predict_proba(ask))
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        active=ix,
        ids=ids[ix],
        labels=y[t],
        statuses=[real, fake],
        base=base,
        controlled=controlled,
        domain=domain,
        joint=joint,
        protocol=sha256(PROTO),
    )
    tmp.replace(dest)
    print(tag, len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for tag in sys.argv[1:]:
        run(tag)
