"""Give native in-context and tree classifiers receipt projections learned on other bookings."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from experiments.receipt_index_directions_d05.run import roster, get_rows, teacher, transform, directions
from experiments.independent_booking_partition_d05.worker import four, predict
from experiments.catboost_single_missing_d03.run import CATEGORIES, fit
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "native_receipt_index_d05"
REPORT = ROOT / "reports" / OUT.name


def coordinates(v, home, p, y, disc, ask, active):
    residual = y[disc].astype(float) - p[disc]
    rng = np.random.default_rng(575)
    sham = residual.copy()
    strata = pd.DataFrame(
        dict(
            home=home[disc],
            positive=(v[disc] > 0).sum(1),
            risk=np.digitize(p[disc], np.quantile(p[disc], [0.2, 0.4, 0.6, 0.8])),
        )
    )
    for group in strata.groupby(list(strata), sort=True).indices.values():
        sham[group] = rng.permutation(residual[group])
    out = np.full((3, len(ask), 6), np.nan)
    for world in np.unique(home[ask][active[ask]]):
        rows = np.flatnonzero(home[disc] == world)
        if len(rows) < 70:
            rows = np.arange(len(disc))
        select = np.flatnonzero((home[ask] == world) & active[ask])
        for form, kind in enumerate(("rank", "log")):
            train = disc[rows]
            z = transform(v[train], v[np.r_[train, ask[select]]], kind)
            z -= z[: len(train)].mean(0)
            e, U = np.linalg.eigh(np.cov(z[: len(train)].T))
            white = z @ ((U / np.sqrt(e + 0.05 * max(e.mean(), 1e-5))) @ U.T)
            w = [U[:, ::-1][:, :3], *[directions(white[: len(train)], r[rows]) for r in (residual, sham)]]
            for j, mat in enumerate(w):
                out[j, select, form * 3 : form * 3 + 3] = white[len(train) :] @ mat
    np.testing.assert_array_equal(np.isfinite(out), np.broadcast_to(active[ask][None, :, None], out.shape))
    return out


def run(tag, x, y, g, ids, v, home, active):
    t, q = get_rows(tag)
    src = (
        ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        if tag.startswith("alt")
        else ART / "tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
    )
    with np.load(src) as z:
        s = z["anchor"]
        np.testing.assert_array_equal(z["ids"], ids[q])
    ref, hashes = teacher(tag, ids, t, q)
    hashes = np.append(hashes, sha256(src))
    dest = OUT / f"{tag}.npz"
    proto = sha256(REPORT / "protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["source"], hashes)
            assert z["protocol"].item() == proto
        return
    p = np.full(len(ids), np.nan)
    p[np.r_[t, q]] = ref
    disc = t[active[t] & ~np.isin(g[t], g[s])]
    ix = q[active[q]]
    ask = np.r_[s, ix]
    assert not np.isin(g[disc], g[ask]).any()
    coords = coordinates(v, home, p, y, disc, ask, active)
    col = [f"ReceiptDirection{j}" for j in range(6)]
    output = []
    for arm in coords:
        frame = x.iloc[ask].copy().reset_index(drop=True)
        frame[col] = arm
        support = np.arange(len(s))
        query = np.arange(len(s), len(ask))
        context = predict(frame, y[s], support, query)
        for c in CATEGORIES:
            frame[c] = frame[c].fillna("__MISSING__").astype(str)
        tree = fit(frame, y[s], support).predict_proba(frame.iloc[query])[:, 1]
        output.append([context, tree])
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ix=ix,
        s=s,
        disc=disc,
        ids=ids[q],
        labels=y[t],
        support=ids[s],
        source=hashes,
        protocol=proto,
        p=output,
        teacher=p[q],
        projection=coords[:, len(s) :],
    )
    tmp.replace(dest)
    print(tag, len(disc), len(ix), flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    x, y, g, ids = four.load_manifest()
    for c in x.select_dtypes(include=["object", "string"]):
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    data = roster(ids)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    with threadpool_limits(2):
        for tag in sys.argv[1:]:
            run(tag, x, y, g, ids, *data)
