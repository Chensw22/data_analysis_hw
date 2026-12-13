"""Combine the marginal spatial prediction with routed Causilo.

The candidate removes the parent logit on the small G-deck party subset.
Its absolute prediction is compared with both the incumbent and candidate 05.
"""

import json
import os
from shutil import copyfile
import pandas as pd
import subprocess
import tempfile
import numpy as np
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.zone_d14.run import OUT, ROOT, data, graph, score, get_rows, odds
from experiments.zone_d14.random_effect import integrated
from experiments.zone_d14.assess import paired
from experiments.local_d14.shortlist import archive
from online_iteration_d11 import freeze
from experiments.local_d14.evaluate import ART, REPORT, compare, sha256
from experiments.lightpfn_d02.run import load_manifest

WEIGHTS = ART / "causilo_d02/model.safetensors"
CACHED = ART / "causilo_four_member_context_d02"


def cluster(x, g, t, b, k, out=OUT):
    distance, route = distances(x, t, b)
    received = np.full(len(b), np.nan)
    for c in np.unique(route):
        selected = np.sort(t[np.argsort(distance[:, c], kind="stable")[:2048]])
        ask = b[route == c]
        path = out / f"regional_{k}_{c}.npz"
        assert not np.intersect1d(g[selected], g[ask]).size
        if not path.exists():
            with tempfile.TemporaryDirectory() as tmp:
                plan = tmp + "/input.npz"
                np.savez_compressed(plan, train=selected, query=ask)
                env = dict(
                    os.environ,
                    DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib"),
                )
                subprocess.run(
                    [
                        str(ROOT / ".venv-tabpfn/bin/python"),
                        "-B",
                        str(ROOT / "experiments/causilo_four_member_context_d02/predict_worker.py"),
                        plan,
                        str(path),
                        "cpu",
                    ],
                    env=env,
                    check=True,
                )
        with np.load(path) as z:
            np.testing.assert_array_equal(z["train"], selected)
            np.testing.assert_array_equal(z["query"], ask)
            received[route == c] = z["p"]
    assert np.isfinite(received).all()
    return odds(received)


def fresh():
    assert sha256(WEIGHTS) == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    x, y, g, ids = load_manifest()
    models, eligible, gates = graph(ids, g, 0.5)
    (design, prior), pop = models["shared_field"]
    parent = np.full(len(y), np.nan)
    deltas = {key: np.zeros(len(y)) for key in ("zone", "regional", "paired", "veto")}
    bills = np.full(len(y), np.nan)
    parts = []
    for k in range(4):
        with np.load(ART / f"replication_d14/fold{k}.npz") as z:
            t, q = z["t"], z["q"]
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert np.isnan(parent[q]).all() and not np.intersect1d(g[t], g[q]).size
            parent[q] = expit(odds(z["pred"]).mean(0))
            bills[q] = z["bills"]
        b = q[gates["party"][q]]
        a = cluster(x, g, t, b, k)
        target = integrated(design, prior, g, t[pop[t]], b, y, eligible, False)
        base = odds(parent[b])
        deltas["zone"][b] = 0.75 * (target - base)
        for key, d in overlays(base, a, deltas["zone"][b]).items():
            deltas[key][b] = d
        parts.append(q)
    assert np.isfinite([parent, bills]).all()
    assert not np.any(bills * deltas["paired"])
    deltas["bills_paired"] = deltas["paired"] + bills
    report = {}
    for key, d in deltas.items():
        r = compare(y, parent, d, np.arange(len(y)))
        r["fold_net"] = [compare(y, parent, d, q)["net"] for q in parts]
        report[key] = r
        print("replication", key, r, flush=True)
    assert report["zone"] == json.loads((REPORT / "replication.json").read_text())["results"]["joint"]
    return report


def overlays(base, regional, zone):
    return dict(
        regional=0.75 * (regional - base),
        paired=zone + 0.25 * (regional - base),
        veto=zone * ((base + zone >= 0) == (regional >= 0)),
    )


def routed_predictions(s):
    ids, g, y, _, bases, views = s
    n = len(y)
    routed = {k: np.full(len(ids), np.nan) for k in bases}
    for tag, (requested, _) in views.items():
        t, q = get_rows(tag)
        np.testing.assert_array_equal(q, requested)
        assert not np.intersect1d(g[t], g[q]).size
        if tag.startswith("alt"):
            with np.load(ART / f"independent_booking_partition_d05/fold{tag[3:]}_context_reference.npz") as z:
                for key, a in dict(t=t, q=q, ids=ids[q], labels=y[t], support_labels=y[z["support"]]).items():
                    np.testing.assert_array_equal(z[key], a)
                assert np.isin(z["support"], t).all()
                routed["alt"][q] = z["causal"]
        else:
            for c in range(6):
                with np.load(CACHED / f"{tag}_cluster{c}.npz") as z:
                    ask = z["query"]
                    assert np.isin(ask, q).all() and np.isnan(routed["fold"][ask]).all()
                    assert len(z["train"]) == 2048 and np.isin(z["train"], t).all()
                    routed["fold"][ask] = z["p"]
            assert np.isfinite(routed["fold"][q]).all()
    with np.load(CACHED / "aligned.npz") as z:
        np.testing.assert_array_equal(ids[:n], z["ids"])
        np.testing.assert_array_equal(routed["fold"][:n], z["cluster4"])
    return routed


def historical(s):
    ids, g, y, _, bases, _ = s
    n = len(y)
    party = graph(ids, g, 0.5)[2]["party"]
    routed = routed_predictions(s)
    with np.load(OUT / "joint_party.npz") as z:
        np.testing.assert_array_equal(ids[n:], z["ids"])
        old = dict(fold=np.r_[z["fold"], z["delta"]], alt=np.r_[z["alt"], np.full(len(ids) - n, np.nan)])
    changes = {}
    for k, p in bases.items():
        use = party & np.isfinite(p)
        if k == "alt":
            use[n:] = False
        for name, d in overlays(odds(p[use]), odds(routed[k][use]), old[k][use]).items():
            result = np.zeros(len(ids))
            result[use] = d
            result[~np.isfinite(old[k])] = np.nan
            changes.setdefault(name, {})[k] = result
    report = {}
    _, parent = score(s, old)
    for name, d in changes.items():
        r, test = score(s, d)
        r["changes_vs_05"] = int((parent != test).sum())
        for k, p in bases.items():
            q = np.flatnonzero(np.isfinite(d[k][:n]))
            r["orders_" + k] = paired(g, y, p, d[k][:n])
            r["relative_to_05_" + k] = compare(y, expit(odds(p) + old[k]), d[k] - old[k], q)
        print(name, r, flush=True)
        report[name] = r
    return report, changes["paired"]


def stability(s, shift):
    # Rebuild the absolute prediction without using the cached logit correction.
    ids, g, y, _, bases, _ = s
    t, q = get_rows("full")
    expected = odds(bases["fold"][q]) + shift["fold"][q]
    routed = np.full(len(ids), np.nan)
    for c in range(6):
        with np.load(CACHED / f"full_cluster{c}.npz") as z:
            routed[z["query"]] = z["p"]
    result = {}
    for fraction in (0.5, 0.25, 0.75):
        fields, eligible, gates = graph(ids, g, fraction)
        (x, prior), pop = fields["shared_field"]
        b = q[gates["party"][q]]
        spatial = integrated(x, prior, g, t[pop[t]], b, y, eligible, False, order=64)
        raw = odds(bases["fold"][q])
        raw[gates["party"][q]] = 0.75 * spatial + 0.25 * odds(routed[b])
        assert np.isfinite(raw).all()
        diff = int(np.sum((raw >= 0) != (expected >= 0)))
        if fraction == 0.5:
            assert diff == 0
        result[str(fraction)] = dict(
            changes=diff, max_probability_delta=float(np.max(np.abs(expit(raw) - expit(expected))))
        )
    return result


BILLS = [ART / f"bills_d14/{name}.npz" for name in ("censor_pay", "retail_both")]


def with_bills(s, change):
    ids, g, y, _, bases, _ = s
    n = len(y)
    both = {k: d.copy() for k, d in change.items()}
    for path in BILLS:
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            for k in bases:
                shift = np.r_[z[k], z["delta"] if k == "fold" else np.full(len(ids) - n, np.nan)]
                np.testing.assert_array_equal(np.isfinite(shift), np.isfinite(change[k]))
                assert np.nansum(np.abs(change[k] * shift)) == 0
                both[k] += shift
    row, labels = score(s, both)
    for k, p in bases.items():
        row["orders_" + k] = paired(g, y, p, both[k][:n])
    original = bases["fold"][n:] >= 0.5
    bills = pd.read_csv(ART / "local_d14/shortlist/01_bills.csv")
    np.testing.assert_array_equal(ids[n:], bills.PassengerId)
    np.testing.assert_array_equal(labels, score(s, change)[1] ^ (original != bills.Transported.to_numpy()))
    return both, row


def release(s, detail, shift, key):
    ids, _, y, _, bases, _ = s
    n = len(y)
    parent = bases["fold"][n:]
    delta = shift["fold"][n:]
    labeled = odds(parent) + delta >= 0
    combined = key == "bills_paired"
    number, name = (8, "bills_regional") if combined else (7, "regional")
    prior = archive(ids[n:])
    for path in (ART / "local_d14/shortlist").glob(f"0[1-{number - 1}]_*.csv"):
        df = pd.read_csv(path)
        np.testing.assert_array_equal(df.PassengerId, ids[n:])
        prior[sha256(path)] = df.Transported.to_numpy()
    assert not any(np.array_equal(labeled, a) for a in prior.values())
    sources = [OUT / "joint_party.npz"] + [CACHED / f"full_cluster{k}.npz" for k in range(6)]
    method = "On the G-deck party scope of 05 use 75% marginal spatial and 25% regional Causilo log odds. Keep all other predictions fixed."
    if combined:
        method = method.replace(
            "Keep all other predictions fixed.", "Add the disjoint bill correction of 01."
        )
        sources.extend(BILLS)
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=method,
        sources={str(p.relative_to(ROOT)): sha256(p) for p in sources},
        validation=dict(historical=detail["historical"][key], partition_20261214=detail["replication"][key]),
        details="reports/local_d14/regional.json",
    )
    packet = dict(
        ids=ids[n:],
        parent=parent,
        recipe="increment",
        old=np.full(len(labeled), 0.5),
        new=expit(delta),
        weight=1.0,
    )
    proposal = freeze(name, packet, evidence, batch="d14")
    csv = ART / proposal / "submission.csv"
    table = pd.read_csv(csv)
    np.testing.assert_array_equal(ids[n:], table.PassengerId)
    np.testing.assert_array_equal(labeled, table.Transported)
    target = ART / f"local_d14/shortlist/{number:02d}_{name}.csv"
    copyfile(csv, target)
    assert sha256(csv) == sha256(target)
    return dict(file=str(target.relative_to(ROOT)), sha256=sha256(target), proposal=proposal)


def run():
    s = data()
    report, change = historical(s)
    check = fresh()
    combined, report["bills_paired"] = with_bills(s, change)
    detail = dict(
        reference="59789584",
        historical=report,
        replication=check,
        physical_weight_at_64_nodes=stability(s, change),
        scope="Exploratory. Historical comparisons preceded four-fold refitting. All labels reused. Regional and veto are controls. Alternatives to 05 and 06 without automatic upload. The disjoint combination with 01 was added after reviewing the four-fold results.",
    )
    row = report["paired"]
    if (
        all(
            row[k][0] > row[k][1] and row[k][2] > 0 and row["orders_" + k]["net_without_best"] > 0
            for k in ("fold", "alt")
        )
        and row["changes_vs_05"]
        and check["paired"]["net"] > 0
        and check["paired"]["log_gain"] > 0
    ):
        keys = ("paired", "bills_paired")
        assert all(check[k]["net"] > 0 and check[k]["log_gain"] > 0 for k in keys)
        assert all(
            report[k][v][0] > report[k][v][1] and report[k][v][2] > 0 for v in ("fold", "alt") for k in keys
        )
        detail["candidates"] = [release(s, detail, d, k) for d, k in zip((change, combined), keys)]
    (REPORT / "regional.json").write_text(json.dumps(detail, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
