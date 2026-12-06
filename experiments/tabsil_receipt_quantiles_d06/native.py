"""Integrate the author's regression distribution for both possible passenger outcomes."""

from pathlib import Path
import argparse
import gc
import hashlib
import json
import resource
import sys
import time
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/tabsil_receipt_quantiles_d06"
REPORT = ROOT / "reports" / OUT.name
RELEASE = ROOT / "artifacts/tabsil_15_d05"
FEES = ["RoomService", "Spa", "VRDeck", "FoodCourt", "ShoppingMall"]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def estimator():
    spec = json.loads(
        (ROOT / "reports/author_ensemble_forecasts_d05/protocol.json").read_text()
    )["sources"]["tabsil"]
    assert sha(RELEASE / "model.safetensors") == spec["sha256"]
    wheel = RELEASE / "tabsil-0.2.2-py3-none-any.whl"
    assert sha(wheel) == spec["wheel_sha256"]
    with zipfile.ZipFile(wheel) as z:
        for name in z.namelist():
            if name.startswith("tabsil/") and name.endswith(".py"):
                assert (RELEASE / "package" / name).read_bytes() == z.read(name)
    sys.path.insert(0, str(RELEASE / "package"))
    from tabsil import TabSilRegressor

    model = TabSilRegressor(
        model=RELEASE, n_estimators=1, random_state=441, device="cpu"
    )
    model.model.inference_chunk_cells = 32768
    return model


def manifest():
    train, test = [
        pd.read_csv(ROOT / f"data/official/{name}.csv") for name in ("train", "test")
    ]
    raw = pd.concat([train.drop(columns="Transported"), test], ignore_index=True)
    ids = raw.PassengerId.to_numpy(str)
    g = ids.astype("U4")
    fields = raw[["HomePlanet", "CryoSleep", "Destination", "Age", "VIP"]].copy()
    fields[["Deck", "CabinNumber", "Side"]] = raw.Cabin.str.split("/", expand=True)
    fields["CabinNumber"] = pd.to_numeric(fields.CabinNumber)
    fields["BookingSize"] = pd.Series(g).map(pd.Series(g).value_counts())
    amounts = raw[FEES].to_numpy(float)
    personal = amounts[:, :3].sum(1)
    retail = amounts[:, 3:].sum(1)
    eligible = (personal > 0) & (retail > 0) & np.isfinite(amounts).all(1)
    used = amounts > 0
    fields["LogTotal"] = np.log1p(personal + retail)
    for j, col in enumerate(FEES):
        fields[f"Used{col}"] = used[:, j].astype(int)
    for col in ("HomePlanet", "CryoSleep", "Destination", "VIP", "Deck", "Side"):
        fields[col] = fields[col].astype("string")
    planet = pd.factorize(raw.HomePlanet.fillna("?"), sort=True)[0]
    cluster = (planet * 4 + used[:, :3].sum(1)) * 3 + used[:, 3:].sum(1)
    return (
        fields,
        ids,
        train.Transported.astype(int).to_numpy(),
        np.log1p(personal) - np.log1p(retail),
        eligible,
        cluster,
    )


def plan(tag, ids, eligible):
    if tag.startswith("alt"):
        path = (
            ROOT / "artifacts/independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
        )
        tk = "t"
    else:
        path = (
            ROOT / "artifacts/tabicl_hierarchical_regions_d04" / f"{tag}_geometry.npz"
        )
        tk = "train"
    with np.load(path) as z:
        t, q = z[tk], z["q"]
    g = ids.astype("U4")
    banks = np.random.default_rng(4821).permutation(np.unique(g[t]))
    a = np.isin(g[t], banks[: len(banks) // 2])
    s = t[a & eligible[t]]
    cal = t[~a & eligible[t]]
    assert not np.isin(g[t], g[q]).any() and not np.isin(g[s], g[cal]).any()
    return t, q, s, cal, np.r_[cal, q[eligible[q]]], sha(path)


def masses(logp, borders, cuts):
    p = logp.detach().double().exp().numpy()
    b = borders.detach().double().numpy()
    assert np.all(np.diff(b) > 0) and b.ndim == 1 and p.shape[1] == len(b) - 1
    assert (
        b[1] <= cuts[0] < cuts[-1] <= b[-2]
    )  # All finite cuts are in interior, uniform-density buckets.
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-5)
    p /= p.sum(1, keepdims=True)
    loc = np.searchsorted(b, cuts, side="right") - 1
    fraction = (cuts - b[loc]) / (b[loc + 1] - b[loc])
    cumul = np.c_[np.zeros(len(p)), p.cumsum(1)]
    cdf = cumul[:, loc] + p[:, loc] * fraction
    result = np.diff(np.c_[np.zeros(len(p)), cdf, np.ones(len(p))], axis=1)
    # Independently integrate the mass of every author bucket over each coarse interval.
    overlap = np.clip((cuts[None, :] - b[:-1, None]) / np.diff(b)[:, None], 0, 1)
    matrix = np.diff(
        np.column_stack([np.zeros(len(b) - 1), overlap, np.ones(len(b) - 1)]), axis=1
    )
    np.testing.assert_allclose(result[:3], p[:3] @ matrix, atol=2e-12, rtol=0)
    assert result.min() > -1e-12
    return result.clip(0, 1)


def forecast(model, features, ratio, labels, s, ask, cuts):
    x = features.iloc[s].copy()
    x["TransportHypothesis"] = labels
    model.fit(x.reset_index(drop=True), ratio[s])
    assert model.contexts_[0][2].n_train == len(s)

    def query(rows, yp):
        inp = features.iloc[rows].copy().reset_index(drop=True)
        inp["TransportHypothesis"] = yp
        lp, borders = model.predict_distribution(inp)
        return masses(lp, borders, cuts)

    dist = np.stack(
        [
            np.vstack([query(ask[i : i + 128], h) for i in range(0, len(ask), 128)])
            for h in (0, 1)
        ]
    )
    check = np.linspace(0, len(ask) - 1, min(11, len(ask)), dtype=int)
    errors = [np.max(abs(query(ask[check], h) - dist[h, check])) for h in (0, 1)]
    assert max(errors) < 3e-4, errors
    np.testing.assert_allclose(dist.sum(2), 1, atol=2e-10)
    model.contexts_ = None
    gc.collect()
    return dist, float(max(errors))


def run(tag, model, raw, probe):
    features, ids, y, ratio, eligible, cluster = raw
    t, q, s, cal, ask, source = plan(tag, ids, eligible)
    if probe:
        s = s[np.linspace(0, len(s) - 1, 96, dtype=int)]
        ask = ask[np.linspace(0, len(ask) - 1, 32, dtype=int)]
    proto = sha(REPORT / "protocol.json")
    dest = OUT / f"{tag}.npz"
    if not probe and dest.exists():
        with np.load(dest) as z:
            for k, v in (
                ("q", q),
                ("t", t),
                ("s", s),
                ("cal", cal),
                ("ask", ask),
                ("ids", ids[ask]),
                ("protocol", proto),
            ):
                np.testing.assert_array_equal(z[k], v)
        return
    start = time.monotonic()
    cuts = np.quantile(ratio[s], np.arange(1, 16) / 16)
    assert np.all(np.diff(cuts) > 0)
    tier = np.searchsorted(
        np.quantile(features.LogTotal.to_numpy()[s], [0.25, 0.5, 0.75]),
        features.LogTotal.to_numpy()[s],
    )
    strata = 4 * cluster[s] + tier
    shuffled = y[s].copy()
    rng = np.random.default_rng(9723)
    for k in np.unique(strata):
        m = np.flatnonzero(strata == k)
        shuffled[m] = rng.permutation(y[s][m])
    assert (shuffled != y[s]).any()
    result, errors = [], []
    for labels in (y[s], shuffled):
        dist, error = forecast(model, features, ratio, labels, s, ask, cuts)
        result.append(dist)
        errors.append(error)
    packet = np.stack(result)
    info = dict(
        context=len(s),
        queries=len(ask),
        output_shape=list(packet.shape),
        source=source,
        protocol=proto,
        batch_errors=errors,
        changed_training_class=int((shuffled != y[s]).sum()),
        largest_class_hypothesis_change=float(abs(packet[0, 0] - packet[0, 1]).max()),
        elapsed_seconds=time.monotonic() - start,
        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    )
    if probe:
        (REPORT / "probe.json").write_text(json.dumps(info, indent=2) + "\n")
    else:
        temp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp,
            t=t,
            q=q,
            s=s,
            cal=cal,
            ask=ask,
            ids=ids[ask],
            bins=np.searchsorted(cuts, ratio[ask]),
            train_bins=np.searchsorted(cuts, ratio[s]),
            cluster=cluster,
            cuts=cuts,
            outcome_prob=packet,
            support_labels=y[s],
            pseudo=shuffled,
            protocol=proto,
            source=source,
        )
        temp.replace(dest)
        info["packet_sha256"] = sha(dest)
        (REPORT / f"{tag}_native.json").write_text(json.dumps(info, indent=2) + "\n")
    print(tag, info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tags", nargs="+")
    parser.add_argument("--probe", action="store_true")
    opts = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    OUT.mkdir(exist_ok=True)
    model = estimator()
    raw = manifest()
    for tag in opts.tags:
        run(tag, model, raw, opts.probe)
