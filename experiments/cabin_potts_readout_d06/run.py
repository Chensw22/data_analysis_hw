"""Fit cabin-field interactions using separate bookings to map and train every readout."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.cabin_potts_field_d06 import field
from experiments.cabin_potts_field_d06.run import layout
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "cabin_potts_readout_d06"
REPORT = ROOT / "reports" / OUT.name
ARMS = ("raw", "lane", "aligned", "shifted")
CAT = sorted(CATEGORIES)
KWARGS = {**SETTINGS, "thread_count": 1}


def roles(groups, seed):
    unique = np.unique(groups)
    half = np.random.default_rng(seed).permutation(unique)[::2]
    return np.isin(groups, half).astype(int)


def predict(train, labels, query):
    model = CatBoostClassifier(**KWARGS)
    model.fit(train, labels, cat_features=CAT)
    return model.predict_proba(query, thread_count=1)[:, 1]


def make_maps(x, y, groups, side, cell, whole, seed):
    # Caller's arrays contain only mapping bookings. Neither readout nor outer rows enter.
    split = roles(groups, seed)
    teacher = np.full(len(y), np.nan)
    for k in (0, 1):
        fit, ask = split != k, split == k
        assert not np.intersect1d(groups[fit], groups[ask]).size
        teacher[ask] = predict(x.iloc[fit], y[fit], x.iloc[ask])
    assert np.isfinite(teacher).all()
    gaps = np.empty((len(field.MODES), 2, field.DECKS * field.BINS))
    for s in (0, 1):
        rows = side == s
        unary = field.unary_costs(cell[rows], y[rows], teacher[rows], 1 / whole[rows])
        for k, mode in enumerate(field.MODES):
            _, energy = field.mincuts(unary, field.edges(field.DECKS, field.BINS, mode))
            gaps[k, s] = energy[:, 0] - energy[:, 1]
    return gaps, teacher, split


def extract(gaps, side, cell):
    features = np.full((len(side), 3), np.nan)
    with_cabin = side >= 0
    selected = gaps[:, side[with_cabin], cell[with_cabin]].T
    features[with_cabin] = np.column_stack((selected[:, 0], selected[:, 1:] - selected[:, :1]))
    return features


def readout(train_x, train_y, query_x, ftrain, fquery):
    preds = [predict(train_x, train_y, query_x)]
    local_train = train_x.assign(LaneEvidence=ftrain[:, 0])
    local_query = query_x.assign(LaneEvidence=fquery[:, 0])
    preds.append(predict(local_train, train_y, local_query))
    for j in (1, 2):
        preds.append(predict(local_train.assign(TransverseEvidence=ftrain[:, j]), train_y,
                             local_query.assign(TransverseEvidence=fquery[:, j])))
    return np.stack(preds)


def packet(tag, x, y, ids, groups, size, side, cell):
    t, q = get_rows(tag)
    outer_groups = groups[q]
    assert not np.intersect1d(groups[t], outer_groups).size
    _, inverse, counts = np.unique(groups[t], return_inverse=True, return_counts=True)
    np.testing.assert_array_equal(counts[inverse], size[t])
    path = OUT / f"{tag}.npz"
    dependency = [sha256(f) for f in (Path(__file__), REPORT / "protocol.json", Path(field.__file__))]
    if not path.exists():
        split = roles(groups[t], 36104)
        maps, halves, ps = [], np.full((2, len(t)), -1), []
        teachers = np.full(len(t), np.nan)
        for k in (0, 1):
            m, r = t[split == k], t[split != k]
            assert not np.intersect1d(groups[m], groups[r]).size
            gap, risk, inner = make_maps(x.iloc[m], y[m], groups[m], side[m], cell[m], size[m], 36108)
            rm = extract(gap, side[r], cell[r])
            qm = extract(gap, side[q], cell[q])
            ps.append(readout(x.iloc[r], y[r], x.iloc[q], rm, qm))
            maps.append(gap)
            halves[k, split == k] = inner
            teachers[split == k] = risk
        np.savez_compressed(path, t=t, q=q, ids=ids[q], train_ids=ids[t], train_y=y[t],
                            role=split, inner=halves, teacher=teachers, gaps=maps, p=ps,
                            arms=ARMS, dependency=dependency)
    with np.load(path) as f:
        for key, val in (("dependency", dependency), ("ids", ids[q]), ("train_ids", ids[t]),
                         ("q", q), ("t", t), ("train_y", y[t]), ("arms", ARMS)):
            np.testing.assert_array_equal(f[key], val)
        ps = f["p"].mean(0)
        assert ps.shape == (4, len(q)) and np.isfinite(ps).all()
        role = f["role"]
        counts = []
        for k in (0, 1):
            m, r = t[role == k], t[role != k]
            inner = f["inner"][k, role == k]
            sets = [set(groups[m[inner == s]]) for s in (0, 1)] + [set(groups[r]), set(outer_groups)]
            assert all(a.isdisjoint(b) for i, a in enumerate(sets) for b in sets[:i])
            counts.append(dict(map_inner0_bookings=len(sets[0]), map_inner1_bookings=len(sets[1]),
                               map_rows=len(m), readout_bookings=len(sets[2]), readout_rows=len(r),
                               query_bookings=len(sets[3]), query_rows=len(q)))
    print(tag, "fitted", len(q), flush=True)
    return q, ps, dict(sha256=sha256(path), roles=counts)


def evaluate(tags, data, center, known, late, earth):
    x, y, ids, *_ = data
    panel = np.full((7, len(y)), np.nan)
    packets, fold = {}, np.full(len(y), -1)
    for tag in tags:
        q, p, audit = packet(tag, *data)
        assert np.all(fold[q] < 0)
        if tag.startswith("alt"):
            path = ART / "independent_booking_partition_d05" / f"fold{tag[3:]}_readouts.npz"
            with np.load(path) as z:
                np.testing.assert_array_equal(z["ids"], ids[q])
                ref = z["parent"]
            audit["reference_sha256"] = sha256(path)
        else:
            ref = center[q]
        moved = replay(ref, p[1], p[2:], .25, 1e-7)
        panel[:, q] = np.vstack([p, ref, moved])
        packets[tag], fold[q] = audit, int(tag[-1])
    chosen = fold >= 0
    if len(tags) == 5:
        np.testing.assert_array_equal(chosen, np.ones_like(known) if tags[0].startswith("alt") else known)
    pairs = dict(lane_vs_raw=(0, 1), aligned_vs_lane=(1, 2), shifted_vs_lane=(1, 3),
                 aligned_vs_raw=(0, 2), aligned_vs_shifted=(3, 2), transfer=(4, 5),
                 control_transfer=(4, 6), transfer_vs_control=(6, 5))
    masks = {"overall": chosen, "earth_sleep_zero": chosen & earth[:len(y)], "historical_later": chosen & late,
             "common_historical": chosen & known, **{tag: fold == int(tag[-1]) for tag in tags}}
    return dict(scores={key: {arm: comparison(y[m], panel[a, m], panel[b, m]) for arm, (a, b) in pairs.items()}
                        for key, m in masks.items()}, packets=packets)


def main():
    raw, y, groups, ids = load_manifest()
    order, truth, members, known, late = load_members()
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_array_equal(y, truth)
    assert raw.shape[1] == 15
    for c in CAT:
        raw[c] = raw[c].fillna("__MISSING__").astype(str)
    side, cell, earth = layout(ids)
    _, inverse, counts = np.unique(groups, return_inverse=True, return_counts=True)
    args = ((raw, y, ids, groups, counts[inverse], side, cell), members.mean(0), known, late, earth)
    pilot = evaluate(["fold4", "fold0"], *args)
    result = dict(protocol_sha256=sha256(REPORT / "protocol.json"), pilot=pilot)
    scores = pilot["scores"]["overall"]
    progressed = any(scores[real]["net"] > max(0, scores[sham]["net"]) for real, sham in
                     (("aligned_vs_lane", "shifted_vs_lane"), ("transfer", "control_transfer")))
    result.update(pilot_passed=progressed, eligible=False)
    if progressed:
        h, a = (evaluate([f"{prefix}{k}" for k in range(5)], *args) for prefix in ("fold", "alt"))
        result.update(historical=h, repartitioned=a)
        result["eligible"] = all(r["scores"]["overall"]["transfer"]["net"] >
                                 max(0, r["scores"]["overall"]["control_transfer"]["net"]) for r in (h, a)) and (
                                     h["scores"]["historical_later"]["transfer"]["net"] >= 0)
    for k in ("pilot", "historical", "repartitioned"):
        if k in result:
            for s in ("overall", "earth_sleep_zero", "historical_later"):
                data = result[k]["scores"][s]
                print(k, s, [data[a]["net"] for a in ("aligned_vs_lane","shifted_vs_lane","transfer","control_transfer")])
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
