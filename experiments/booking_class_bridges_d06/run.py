"""Estimate within-domain outcome odds via both outcome classes of the other domain."""

import json
from itertools import combinations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

OUT = ROOT / "artifacts/booking_class_bridges_d06"
REPORT = ROOT / "reports" / OUT.name
PROTOCOL = REPORT / "protocol.json"
PAIRS = list(combinations(range(4), 2))


def shuffle_bookings(x, groups, y, t):
    shuffled = y[t].copy()
    buckets = {}
    rows_by_group = pd.Series(np.arange(len(t))).groupby(groups[t]).indices
    for local in rows_by_group.values():
        train = t[local]
        order = np.argsort(train, kind="stable")
        positions = local[order]
        first = t[positions[0]]
        key = (len(positions), x.HomePlanet.iat[first], (x.CryoSleep.iloc[train] == "True").mean() >= 0.5)
        buckets.setdefault(key, []).append(positions)
    rng = np.random.default_rng(80634)
    for group in buckets.values():
        block = np.stack(group)
        shuffled[block] = y[t[block[rng.permutation(len(block))]]]
        np.testing.assert_array_equal(np.sort(shuffled[block].sum(1)), np.sort(y[t[block]].sum(1)))
        np.testing.assert_array_equal(shuffled[block].sum(0), y[t[block]].sum(0))
    return shuffled


def edge(x, t, q, classes, a, b):
    train = (classes == a) | (classes == b)
    labels = classes[train] == b
    assert min(np.bincount(labels.astype(int))) > 0
    model = CatBoostClassifier(**SETTINGS)
    model.fit(x.iloc[t[train]], labels, cat_features=[c for c in x if c in CATEGORIES])
    np.testing.assert_array_equal(model.classes_, [False, True])
    return model.predict(x.iloc[q], prediction_type="RawFormulaVal")


def decode(edges, domain):
    assert edges.shape == (len(PAIRS), len(domain))
    odds = np.zeros((4, 4, len(domain)))
    for (a, b), value in zip(PAIRS, edges, strict=True):
        odds[a, b] = value
        odds[b, a] = -value
    paths = np.empty((3, len(domain)))
    for kind in (0, 1):
        a, b = 2 * kind, 2 * kind + 1
        m = domain == kind
        paths[0, m] = odds[a, b, m]
        for j, h in enumerate((2 - a, 3 - a), 1):
            paths[j, m] = odds[a, h, m] + odds[h, b, m]
    return paths


def verify():
    rng = np.random.default_rng(410)
    masses = rng.dirichlet(np.array([.5, 1, 3, .8]), 113).T
    edges = np.stack([np.log(masses[b]/masses[a]) for a, b in PAIRS])
    domain = rng.integers(0, 2, masses.shape[1])
    rows = np.arange(len(domain))
    target = np.log(masses[domain*2+1, rows] / masses[domain*2, rows])
    np.testing.assert_allclose(decode(edges, domain), np.tile(target, (3, 1)), atol=1e-12)


def fold(tag, x, y, group, ids, domain):
    t, q = get_rows(tag)
    assert np.intersect1d(group[t], group[q]).size == 0
    true_classes = domain[t]*2 + y[t]
    fake_y = shuffle_bookings(x, group, y, t)
    fake_classes = np.stack([domain[t]*2 + np.where(domain[t] == d, y[t], fake_y) for d in (0, 1)])
    for z in fake_classes:
        np.testing.assert_array_equal(np.bincount(true_classes), np.bincount(z))
    dig = sha256(PROTOCOL)
    path = OUT / f"{tag}.npz"
    if not path.exists():
        true_edges = np.stack([edge(x, t, q, true_classes, a, b) for a, b in PAIRS])
        null_edges = true_edges.copy()
        for i, (a, b) in enumerate(PAIRS):
            if a//2 == b//2:
                continue
            for d, c in enumerate(fake_classes):
                hit = domain[q] == d
                null_edges[i, hit] = edge(x, t, q[hit], c, a, b)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, t=t, q=q, ids=ids[q], train=ids[t], classes=true_classes,
                            fake_classes=fake_classes, true_edges=true_edges, null_edges=null_edges, protocol=dig)
        temp.replace(path)
    with np.load(path) as z:
        for name, v in (("q", q), ("t", t), ("ids", ids[q]), ("train", ids[t]), ("classes", true_classes),
                        ("fake_classes", fake_classes), ("protocol", dig)):
            np.testing.assert_array_equal(z[name], v)
        real, sham = (decode(z[k], domain[q]) for k in ("true_edges", "null_edges"))
    np.testing.assert_array_equal(real[0], sham[0])
    p = expit(np.stack([real[0], real.mean(0), sham.mean(0)]))
    assert np.all((p > 0) & (p < 1))
    return q, p, sha256(path)


def summary(tags, x, y, group, ids, domain, center, mask, late):
    native = np.full((3, len(y)), np.nan)
    transfer = np.full((3, len(y)), np.nan)
    files = {}
    for tag in tags:
        q, p, files[tag] = fold(tag, x, y, group, ids, domain)
        base = references(tag, ids, y, center)["four_model"] if tag.startswith("alt") else center[q]
        transfer[0, q] = base
        transfer[1:, q] = replay(base, p[0], p[1:], .25, 1e-7)
        native[:, q] = p
        print(tag, [(a, comparison(y[q], base, transfer[j, q])["net"]) for j, a in ((1,"real"), (2,"sham"))], flush=True)
    np.testing.assert_array_equal(np.isfinite(transfer[0]), mask)
    result = {"files": files}
    for label, m in (("overall", mask), ("later", late), ("solo", mask & (domain[:len(y)] == 0)),
                     ("grouped", mask & (domain[:len(y)] == 1))):
        result[label] = {a: {"native": comparison(y[m], native[0, m], native[j, m]),
                              "transfer": comparison(y[m], transfer[0, m], transfer[j, m])}
                         for j, a in ((1,"real"), (2,"sham"))}
    return result


def main():
    verify()
    ids, y, members, known, late = load_members()
    x, labels, group, order = load_manifest()
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(labels, y)
    domain = (x.pop("BookingSize").to_numpy() > 1).astype(int)
    for c in CATEGORIES:
        x[c] = x[c].fillna("?").astype(str)
    center = members.mean(0)
    common = (x, y, group, ids, domain)
    report = {"protocol": sha256(PROTOCOL)}
    for prefix, mask in (("fold", known), ("alt", np.ones_like(known))):
        tags = [f"{prefix}{n}" for n in (4, 0, 1, 2, 3)]
        report[prefix] = summary(tags, *common, center, mask, late)
        (REPORT / f"{prefix}.json").write_text(json.dumps(report[prefix], indent=2) + "\n")
    def improved(key):
        real, sham = [report[key]["overall"][a]["transfer"]["net"] for a in ("real","sham")]
        return real > max(0, sham)
    native = report["fold"]["overall"]["real"]["native"]
    eligible = (improved("fold") and improved("alt") and report["fold"]["later"]["real"]["transfer"]["net"] >= 0
                and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    report["eligible"] = eligible
    if eligible:
        q, p, report["full"] = fold("full", *common)
        pred = replay(center[q], p[0], p[1], .25, 1e-7)
        freeze(ids[q], center[q], p[0], p[1], pred, report, version="rank_first_booking_class_bridges", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print("eligible", eligible, flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
