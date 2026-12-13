"""Local recalibration of the two neighbor heads behind 59789584.

The experimental comparison reuses the development holdouts. No call sends
predictions anywhere. All test decisions come from historical fold training.
"""

from pathlib import Path
import json
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.support_d13.run import features, raw, fit, FEES
from experiments.challenge_d13.readout import setup, stats
from scored_neighborhood_incumbent import load, odds

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "artifacts/support_d14"
OUT.mkdir(exist_ok=True)


def panels(s):
    ids, groups, y, actual, matched, views, anchors, gates = s
    n = len(y)
    data = raw(ids)
    tags = [f"{name}{j}" for name in ["fold", "alt"] for j in range(5)] + ["full"]
    blocks = {}
    for tag in tags:
        q, x, names = features(tag, ids, y, data)
        np.testing.assert_array_equal(q, views[tag][0])
        assert len(names) == 45 and names[18].startswith("tab_")
        blocks[tag] = x
        print(tag, len(q), flush=True)
    for name, cols in [("earth", slice(18, None)), ("zero", slice(0, 18))]:
        with np.load(ROOT / f"experiments/support_d13/{name}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            np.testing.assert_array_equal(blocks["full"][:, cols], z["x"])
    return {tag: (views[tag][0], blocks[tag]) for tag in tags}


def strata(ids):
    d = pd.concat(
        [pd.read_csv(ROOT / "data/official" / f"{f}.csv") for f in ("train", "test")],
        ignore_index=True,
    )
    np.testing.assert_array_equal(ids, d.PassengerId)
    home = d.HomePlanet.fillna("?")
    sleep = d.CryoSleep.astype(str).fillna("?")
    zero = d[FEES].sum(axis=1).to_numpy() == 0
    earth = home.eq("Earth").to_numpy()
    deck = d.Cabin.str[:1].fillna("?")
    side = d.Cabin.str[-1:].fillna("?")
    solo = ~d.PassengerId.str[:4].duplicated(keep=False)

    def encode(*args):
        z = pd.DataFrame({j: v for j, v in enumerate(args)})
        return z.groupby(list(z.columns)).ngroup().to_numpy()

    return dict(
        earth=earth,
        zero=zero,
        origin=encode(home, zero),
        status=encode(home, sleep, zero, solo),
        lane=encode(home, deck, side, zero),
        travel=encode(sleep, solo, zero),
        solo=solo.to_numpy(),
        count=np.minimum((d[FEES] > 0).sum(axis=1).to_numpy(), 3),
        route=encode(home, d.Destination.fillna("?")),
        booking=encode(home, solo, zero),
    )


def transform(name, x, rows, length, info, gate):
    # Every nuisance statistic uses only the readout's calibration bookings.
    if name == "control":
        return x
    if name.startswith("demean_"):
        key = name.split("_")[1]
        group = info[key][rows]
        train = group[:length]
        mass = np.bincount(train, minlength=group.max() + 1)
        sums = np.zeros((len(mass), x.shape[1]))
        np.add.at(sums, train, x[:length])
        mu = (sums + 24 * x[:length].mean(0)) / (mass[:, None] + 24)
        return x - mu[group]
    if name.startswith("target_"):
        focus = gate[rows].astype(float)
        # Partial pooling. Two kernels model the shared and population effects.
        dev = (focus - focus[:length].mean())[:, None]
        if name == "target_slope":
            return np.column_stack([x, x * dev])
        if name == "target_level":
            return np.column_stack([x, dev])
        return np.column_stack([x, dev, x * dev])
    if name.startswith("level_"):
        key = name.split("_")[1]
        f = gate[rows].astype(float)[:, None]

        def center(v):
            return v - v[:length].mean(axis=0)

        if key == "cross":
            z = np.column_stack([info["zero"][rows], info["earth"][rows]]).astype(float)
            return np.c_[x, center(z)]
        if key == "local":
            # Rows contain the sum over each of three disjoint neighbor rings
            # divided by its square-root population. Projecting along r gives
            # the 80-neighbor background, which is shrunk before ridge fitting.
            r = np.sqrt([8.0, 24.0, 48.0]) / np.sqrt(80.0)
            v = x.reshape(len(x), -1, 3, 3)
            low = (v * r[None, None, :, None]).sum(2, keepdims=True) * r[None, None, :, None]
            return np.c_[(v - 0.75 * low).reshape(len(x), -1), center(f)]
        if key == "solo":
            v = center(info["solo"][rows, None].astype(float))
            return np.c_[x, center(f), v]
        if key == "uncentered":
            return np.c_[x, f]
        if key == "balanced":
            return np.c_[x, center(f), np.full(len(x), 0.5)]
        if key == "cohort":
            return np.c_[x, center(f), (center(f) * x) * 0.5]
        categories = info[key][rows]
        indicators = np.eye(categories.max() + 1)[categories]
        return np.c_[x, center(f), 0.5 * center(indicators)]
    if name.startswith("scale_"):
        v = x.reshape(len(x), -1, 3, 3)
        r = np.sqrt([8.0, 24.0, 48.0]) / np.sqrt(80.0)
        low = (v * r[None, None, :, None]).sum(2, keepdims=True) * r[None, None, :, None]
        if name == "scale_local":
            v = v - 0.75 * low
        elif name == "scale_pool":
            v = 0.4 * v + 0.6 * low
        elif name == "scale_smooth":
            v = (
                np.cumsum(v * np.sqrt([8.0, 24.0, 48.0])[None, None, :, None], axis=2)
                / np.sqrt([8.0, 32.0, 80.0])[None, None, :, None]
            )
        else:
            center = np.mean(v, axis=1, keepdims=True)
            v = 0.4 * v + 0.6 * center
        return v.reshape(len(x), -1)
    raise ValueError(name)


def learn(s, panels, info, arm, name, split=None):
    ids, g, y, current, matched, _, anchors, _ = s
    n = len(y)
    gate = info[arm]
    split = g % 4 if split is None else split
    cols, w, ridge = (slice(0, 18), 0, 24) if arm == "zero" else (slice(18, None), 2, 80)

    def prediction(a, b, x, p, pen):
        assert not np.intersect1d(g[a], g[b]).size
        f = transform(name, x, np.r_[a, b], len(a), info, gate)
        coef = fit(f[: len(a)], p[a], y[a], pen, w)
        return (f[len(a) :] @ coef) * gate[b]

    changes = {}
    with np.load(ROOT / f"experiments/support_d13/{arm}.npz") as z:
        np.testing.assert_array_equal(z["gate"], gate[n:])
        for prefix, (before, proxy, known) in anchors.items():
            d = np.full(len(ids), np.nan)
            rows = []
            blocks = []
            for k in range(5):
                q, X = panels[f"{prefix}{k}"]
                x = X[:, cols]
                for j in range(4):
                    ask = split[q] == j
                    a = q[~ask]
                    b = q[ask]
                    d[b] = prediction(a, b, np.r_[x[~ask], x[ask]], before, ridge * len(q) / 1800)
                rows.append(q)
                blocks.append(x)
            ref = odds(z["held" if prefix == "fold" else "alternate"]) - odds(before[:n])
            d[:n] -= ref
            np.testing.assert_array_equal(np.isfinite(d[:n]), known)
            if prefix == "fold":
                a = np.concatenate(rows)
                b, f = panels["full"]
                x = np.vstack(blocks + [f[:, cols]])
                d[b] = prediction(a, b, x, before, ridge * len(a) / 1350) - z["x"] @ z["beta"] * z["gate"]
            changes[prefix] = d
    return changes


SCHEMES = [
    "control",
    "demean_origin",
    "demean_status",
    "demean_lane",
    "demean_travel",
    "scale_local",
    "scale_pool",
    "scale_smooth",
    "scale_views",
    "target_slope",
    "target_level",
    "target_both",
]

ADDITIONAL = [
    "level_" + k
    for k in (
        "cross",
        "local",
        "solo",
        "uncentered",
        "balanced",
        "cohort",
        "origin",
        "booking",
        "count",
        "route",
    )
]


def evaluate(s, bank, schemes):
    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    info = strata(ids)
    recent = {
        json.loads(p.read_text()).get("file_sha256")
        for p in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    results = {}
    candidates = {}
    for name in schemes:
        z = learn(s, bank, info, "zero", name)
        e = learn(s, bank, info, "earth", name)
        if name == "control":
            for a in (z, e):
                for v in a.values():
                    assert np.nanmax(abs(v)) < 1e-5, np.nanmax(abs(v))
            continue
        for part, sel in [
            ("zero", z),
            ("earth", e),
            ("joint", {k: z[k] + e[k] for k in z}),
        ]:
            key = name + "_" + part
            r = stats(s, sel)
            pred = (odds(current[n:]) + sel["fold"][n:]) >= 0
            h = hashlib.sha256(
                pd.DataFrame(dict(PassengerId=ids[n:], Transported=pred)).to_csv(index=False).encode()
            ).hexdigest()
            r["hash"] = h
            r["duplicate"] = h in recent
            results[key] = r

            def net(t):
                return r[t][0] - r[t][1]

            print(
                key,
                net("fold"),
                net("alt"),
                net("matched"),
                r["changes"],
                r["fold"][2],
                r["alt"][2],
                r["matched"][2],
                r["duplicate"],
                flush=True,
            )
            if (
                not r["duplicate"]
                and net("fold") > 0
                and net("alt") > 0
                and net("matched") >= 0
                and r["changes"] > 0
            ):
                candidates[key] = sel
    return candidates, results


PICK = "level_local_joint"


def export(s, candidates, results):
    ids, g, y, current, held, views, anchors, gates = s
    n = len(y)
    for expected, actual in zip((ids, y, current, held), load()[:4]):
        np.testing.assert_array_equal(expected, actual)
    chosen = candidates[PICK]
    path = OUT / (PICK + ".npz")
    dd = dict(
        ids=ids[n:],
        delta=chosen["fold"][n:],
        fold=chosen["fold"][:n],
        alt=chosen["alt"][:n],
    )
    assert dd["delta"].shape == (4277,) and np.isfinite(dd["delta"]).all()
    np.savez_compressed(path, **dd)
    record = dict(
        reference="59789584",
        scheme=PICK,
        adaptive_selection=True,
        screened=len(results),
        units="Each result is [fixed, harmed, total log likelihood gain]. The matched slice is contained in the development histories.",
        method="Refit both original neighborhood calibrations. Retain a quarter of the broad 80-person component, preserve contrasts across disjoint neighbor rings, and add a target-group indicator centered on the calibration bookings. Four inner readout splits per outer fold. Fit full-test readout on the 8532 historical proxy examples.",
        result=results[PICK],
        fold_net={},
        sha256_npz=hashlib.sha256(path.read_bytes()).hexdigest(),
    )
    with np.load(path) as z:
        for key, v in dd.items():
            np.testing.assert_array_equal(z[key], v)
        for key, (before, base, known) in anchors.items():
            assert z[key].shape == (8693,)
            np.testing.assert_array_equal(np.isfinite(z[key]), known)
            net = []
            for k in range(5):
                q = views[f"{key}{k}"][0]
                a = (odds(base[q]) + z[key][q] >= 0) == y[q]
                b = (base[q] >= 0.5) == y[q]
                net.append(int(a.sum() - b.sum()))
            record["fold_net"][key] = net
            cnt = results[PICK][key]
            assert sum(net) == cnt[0] - cnt[1]
        # independent probability-ratio decision check
        a = current[n:] * np.exp(z["delta"]) >= 1.0 - current[n:]
        row = pd.DataFrame(dict(PassengerId=z["ids"], Transported=a)).to_csv(index=False).encode()
        assert hashlib.sha256(row).hexdigest() == results[PICK]["hash"]
        other = candidates["level_booking_joint"]["fold"][n:]
        mask = (odds(current[n:]) + other >= 0) != (current[n:] >= 0.5)
        record["other_booking_variant"] = dict(
            changed=int(mask.sum()),
            overlap=int((mask & (a != (current[n:] >= 0.5))).sum()),
        )
    report = dict(selected=record, development_results=results)
    (OUT / "comparison.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    with threadpool_limits(2):
        s = setup()
        bank = panels(s)
        candidates, results = evaluate(s, bank, SCHEMES + ADDITIONAL)
        export(s, candidates, results)
