"""Replace the artificial bipartition by an exact general matching in each booking cell."""

import json
from functools import lru_cache
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.optimize import Bounds, LinearConstraint, linear_sum_assignment, milp
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import NAMES, PROPOSAL
from experiments.booking_party_matching_d06.pairs import candidate_cells, manifest
from experiments.booking_soft_partner_d06.marginals import coefficients
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/partner_general_matching_d06"
REPORT = ROOT / "reports" / ART.name
SOURCE = ART.parent / "booking_party_matching_d06"
ARMS = ("real", "distance", "sham")


def exhaustive(cost):
    @lru_cache(None)
    def best(rows):
        if not rows:
            return 0.
        a, *others = rows
        return min(cost[a, b] + best(tuple(v for v in others if v != b)) for b in others)
    return best(tuple(range(len(cost))))


def general(cost):
    n = len(cost)
    i, j = np.triu_indices(n, k=1)
    incidence = np.zeros((n, len(i)))
    incidence[i, np.arange(len(i))] = incidence[j, np.arange(len(i))] = 1.
    sol = milp(cost[i, j], integrality=np.ones(len(i)), bounds=Bounds(0., 1.),
               constraints=LinearConstraint(incidence, 1., 1.), options={"mip_rel_gap": 0.})
    assert sol.success and sol.status == 0 and sol.mip_gap <= 1e-9
    match = np.full(n, -1, int)
    a, b = i[sol.x > .5], j[sol.x > .5]
    match[a], match[b] = b, a
    np.testing.assert_array_equal(np.sort(match), np.arange(n))
    np.testing.assert_array_equal(match[match], np.arange(n))
    value = cost[a, b].sum()
    np.testing.assert_allclose(value, sol.fun, atol=1e-7)
    if n <= 10:
        np.testing.assert_allclose(value, exhaustive(cost), atol=1e-7)
    return match, value


def build(full, left, right, g):
    cells = candidate_cells(full)
    banks = [np.sort(np.r_[a, b]) for a, b in cells]
    co = coefficients(full, left, right, [(bank, bank) for bank in banks])
    with np.load(SOURCE / "pairs.npz") as prev:
        old = np.full((3, g.max() + 1), -1, int)
        old[:, prev["booking"]] = [prev[a] for a in ARMS]
    new, gains, ties = np.full_like(old, -1), np.zeros(3), np.zeros(3, int)
    start = 0
    for members in banks:
        n = len(members)
        scores = co[start:start + n * n].reshape(n, n, 2)
        start += n * n
        np.testing.assert_allclose(scores, scores.transpose(1, 0, 2), atol=1e-8)
        d = np.log1p(np.abs(members[:, None] - members[None, :]))
        for k, cost in enumerate((.1 * d - scores[:, :, 0], d, .1 * d - scores[:, :, 1])):
            i, j = linear_sum_assignment(cost[::2, 1::2])
            value = cost[2*i, 2*j+1].sum()
            old_index = np.searchsorted(members, old[k, members])
            registered = cost[np.arange(n), old_index].sum() / 2
            np.testing.assert_allclose(value, registered, atol=1e-8, rtol=0)
            ties[k] += int(np.any(members[2*j+1] != old[k, members[2*i]]))
            matched, optimal = general(cost)
            assert optimal <= registered + 1e-7
            gains[k] += registered - optimal
            new[k, members] = members[matched]
    assert start == len(co)
    np.testing.assert_array_equal(new < 0, old < 0)
    return old, new, {"cells": len(cells), "exhaustive_cells": sum(len(v) <= 10 for v in banks),
                      "old_equal_cost_tie_cells": ties.tolist(), "aggregate_affinity_gain": gains.tolist(),
                      "changed_booking_links": (new != old).sum(1).tolist(), "changed_passenger_links": (new[:, g] != old[:, g]).sum(1).tolist()}


def layout(raw, g):
    full, left, right, group, _ = manifest(ROOT)
    np.testing.assert_array_equal(group, g)
    path = ART / "links.npz"
    signature = sha256(REPORT / "protocol.json")
    if not path.exists():
        old, new, detail = build(full, left, right, g)
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, old=old, new=new, protocol=signature, source=sha256(SOURCE / "pairs.npz"), detail=json.dumps(detail))
        temp.replace(path)
    with np.load(path) as z:
        assert z["protocol"] == signature and z["source"] == sha256(SOURCE / "pairs.npz")
        old, new, detail = z["old"], z["new"], json.loads(z["detail"].item())
    sums = np.full((g.max()+2, len(NAMES)), np.nan)
    for k, row in full.items():
        sums[k] = row.summary
    def tables(links):
        return [pd.concat([raw, pd.DataFrame(sums[a[g]], columns=NAMES)], axis=1) for a in links]
    (REPORT / "matching.json").write_text(json.dumps(detail, indent=2) + "\n")
    return tables(new), tables(old), (new[0, g] != old[0, g])


def predict(table, t, q, y, g):
    pack = Pool(table.iloc[t], y[t], group_id=g[t], cat_features=[c for c in table if c in CATEGORIES], thread_count=1)
    model = CatBoostClassifier(**dict(SETTINGS, thread_count=1)).fit(pack)
    return model.predict_proba(table.iloc[q], thread_count=1)[:, 1]


def fold(tag, data):
    new_tables, old_tables, _, y, g, ids, parents = data
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    assert not np.isin(g[t], g[q]).any()
    path = ART / (tag + ".npz")
    dig = sha256(ART / "links.npz")
    if not path.exists():
        new = [predict(f, t, q, y, g) for f in new_tables]
        if tag == "full":
            old = [predict(f, t, q, y, g) for f in old_tables]
            with np.load(ART.parent / PROPOSAL / "prediction_packet.npz") as z:
                np.testing.assert_array_equal(z["new"], old[0])
        else:
            with np.load(SOURCE / (tag + ".npz")) as z:
                np.testing.assert_array_equal(z["t"], t)
                np.testing.assert_array_equal(z["ids"], ids[q])
                old = [z[k] for k in ARMS]
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, t=t, labels=y[t], q=q, ids=ids[q], new=new, old=old, geometry=dig)
        temp.replace(path)
    with np.load(path) as z:
        for k, v in (("t", t), ("labels", y[t]), ("q", q), ("ids", ids[q]), ("geometry", dig)):
            np.testing.assert_array_equal(z[k], v)
        old, new = z["old"], z["new"]
    parent = parents[int(tag.startswith("alt"))][q]
    moved = replay(parent, old, new, .25, 1e-7)
    return q, parent, old, new, moved, sha256(path)


def assess(prefix, data, scope, late):
    _, _, changed, y, *_ = data
    r = {"files": {}, "folds": {}}
    batches = []
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, old, new, moved, r["files"][tag] = fold(tag, data)
        batches.append((q, base, old, new, moved))
        r["folds"][tag] = [comparison(y[q], base, row)["net"] for row in moved]
        print(tag, r["folds"][tag], flush=True)
    q, base, old, new, moved = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    for name, sel in (("overall", np.ones(len(q), bool)), ("later", late[q]), ("changed_partner", changed[q]), ("same_partner", ~changed[q])):
        r[name] = {a: dict(native=comparison(y[q[sel]], old[i, sel], new[i, sel]), transfer=comparison(y[q[sel]], base[sel], moved[i, sel])) for i, a in enumerate(ARMS)}
    return r


def main():
    raw, y, g, ids = load_manifest()
    for col in CATEGORIES:
        raw[col] = raw[col].fillna("?").astype(str)
    order, labels, parent, known, late = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_array_equal(y, labels)
    data = (*layout(raw, g), y, g, ids, (parent, alt))
    r = {"protocol": sha256(REPORT / "protocol.json"), "reference": "59446939"}
    q, base, before, after, test, r["full"] = fold("full", data)
    r["test_changes"] = ((test >= .5) != (base >= .5)).sum(1).tolist()
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    h, v = (r[k]["overall"]["real"]["transfer"]["net"] for k in ("fold", "alt"))
    r["eligible"] = min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["real"]["transfer"]["net"] >= 0 and r["test_changes"][0] > 0
    if r["eligible"]:
        freeze(ids[q], base, before[0], after[0], test[0], r, version="rank_first_general_partner_matching", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
