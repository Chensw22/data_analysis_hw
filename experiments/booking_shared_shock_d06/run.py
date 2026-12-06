"""Fit a shared event on actual bookings, with matched individual and regrouped controls."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.booking_shared_shock_d06 import likelihood as model
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.crossfit_name_effect_d05.run import scores
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/booking_shared_shock_d06"
REPORT = ROOT / "reports" / OUT.name


def fields(ids):
    cols = [
        "PassengerId",
        "CryoSleep",
        "HomePlanet",
        "RoomService",
        "Spa",
        "VRDeck",
        "FoodCourt",
        "ShoppingMall",
    ]
    frame = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{part}.csv", usecols=cols)
            for part in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(frame.PassengerId, ids)
    fees = frame[cols[3:]].fillna(0).to_numpy()
    features = np.column_stack(
        (
            frame.CryoSleep.eq(True),
            frame.HomePlanet.eq("Earth"),
            frame.HomePlanet.eq("Mars"),
            fees.sum(1) > 0,
            np.log1p(fees[:, :3].sum(1)) / 7,
            np.log1p(fees[:, 3:].sum(1)) / 7,
        )
    )
    return features, pd.factorize(frame.HomePlanet.fillna("?"))[0]


def inputs(tag, ids, y, center):
    t, q = get_rows(tag)
    if tag.startswith("alt"):
        base = ROOT / "artifacts/independent_booking_partition_d05"
        path = base / f"fold{tag[3:]}.npz"
        readout = base / f"fold{tag[3:]}_readouts.npz"
        with np.load(path) as a, np.load(readout) as b:
            for key, val in (("ids", ids[q]), ("labels", y[t]), ("t", t), ("q", q)):
                np.testing.assert_array_equal(a[key], val)
            np.testing.assert_array_equal(b["ids"], ids[q])
            p, ref = np.r_[a["train_p"], a["tree"]], b["parent"]
        sources = [sha256(path), sha256(readout)]
    else:
        p, sources = scores(tag, ids, t, q)
        ref = center[q]
    assert len(p) == len(t) + len(q) and np.isfinite(p).all()
    return t, q, p[: len(t)], p[len(t) :], ref, list(sources)


def fold(tag, ids, y, center, feat, planet, group, whole):
    t, q, pt, pq, ref, src = inputs(tag, ids, y, center)
    assert not np.isin(group[t], group[q]).any()
    count = np.bincount(group[t], minlength=len(whole))
    np.testing.assert_array_equal(count[group[t]], whole[group[t]])
    available = np.bincount(group[q], minlength=len(whole))[group[q]] == whole[group[q]]
    true = group[t]
    sham = model.shuffle(
        true, pt, planet[t], 5921 + (0 if tag == "full" else int(tag[-1]))
    )
    actual = model.design(group[q[available]], pq[available], feat[q[available]])
    p = np.broadcast_to(pq, (2, 2, len(q))).copy()
    losses = []
    params = []
    for i, role in enumerate((true, sham)):
        d = model.design(role, pt, feat[t])
        pair = np.stack([model.fit(d, y[t], joint) for joint in (False, True)])
        params.append(pair)
        for j, w in enumerate(pair):
            p[i, j, available] = model.predict(w, actual)
        if tag != "full":
            losses.append(
                model.group_losses(pair[1], actual, y[q[available]])[actual.size > 1]
            )
    file = OUT / f"{tag}.npz"
    np.savez_compressed(
        file,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        p=p,
        params=params,
        ref=ref,
        complete=available,
        source=src,
        protocol=sha256(REPORT / "protocol.json"),
    )
    with np.load(file) as a:
        for i, pair in enumerate(a["params"]):
            for j, w in enumerate(pair):
                np.testing.assert_array_equal(
                    model.predict(w, actual), a["p"][i, j, available]
                )
    return q, ref, p, np.array(losses), int((~available).sum())


def evaluate(prefix, ids, y, center, feat, planet, group, whole, known, late):
    n = len(y)
    native = np.full((2, 2, n), np.nan)
    moved = np.full((2, n), np.nan)
    prior = np.full(n, np.nan)
    losses, source = [], {}
    missing = 0
    for k in range(5):
        tag = f"{prefix}{k}"
        q, parent, p, ll, incomplete = fold(
            tag, ids, y, center, feat, planet, group, whole
        )
        native[:, :, q] = p
        moved[:, q] = replay(parent, p[:, 0], p[:, 1], 0.25, 1e-7)
        prior[q] = parent
        losses.append(ll)
        missing += incomplete
        source[tag] = sha256(OUT / f"{tag}.npz")
        print(tag, comparison(y[q], parent, moved[0, q])["net"], flush=True)
    metrics = dict(files=source, partial_booking_rows=missing)
    for name, mask in (
        ("overall", known),
        ("later", late),
        ("solo", known & (whole[group[:n]] == 1)),
        ("grouped", known & (whole[group[:n]] > 1)),
    ):
        metrics[name] = {
            arm: dict(
                native=comparison(y[mask], native[i, 0, mask], native[i, 1, mask]),
                transfer=comparison(y[mask], prior[mask], moved[i, mask]),
            )
            for i, arm in enumerate(("real", "sham"))
        }
    np.testing.assert_array_equal(np.isfinite(moved[0]), known)
    ll = np.concatenate(losses, axis=1)
    metrics["whole_booking_nll"] = dict(
        multi_bookings=ll.shape[1],
        columns=["shared", "same_marginals_independent"],
        real=ll[0].mean(0).tolist(),
        sham=ll[1].mean(0).tolist(),
    )
    return metrics


def main():
    model.check()
    ids, y, members, known, late = load_members()
    y = y.astype(float)
    center = members.mean(0)
    feat, planet = fields(ids)
    _, group, whole = np.unique(
        ids.astype("U4"), return_inverse=True, return_counts=True
    )
    common = (ids, y, center, feat, planet, group, whole)
    hist = evaluate("fold", *common, known, late)
    alt = evaluate("alt", *common, np.ones_like(known), late)

    def gains(result):
        d = result["overall"]
        return [d[k]["transfer"]["net"] for k in ("real", "sham")]

    real, sham = gains(hist)
    ar, ac = gains(alt)
    joint, independent = hist["whole_booking_nll"]["real"]
    eligible = (
        real > max(0, sham)
        and ar > max(0, ac)
        and hist["later"]["real"]["transfer"]["net"] >= 0
        and joint < independent
    )
    report = dict(
        protocol=sha256(REPORT / "protocol.json"),
        historical=hist,
        repartitioned=alt,
        eligible=eligible,
    )
    if eligible:
        q, ref, p, _, _ = fold("full", *common)
        pred = replay(ref, p[0, 0], p[0, 1], 0.25, 1e-7)
        freeze(
            ids[q],
            ref,
            p[0, 0],
            p[0, 1],
            pred,
            report,
            version="rank_first_booking_shared_shock",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(gains(hist), gains(alt), eligible, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
