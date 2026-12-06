"""Marginalize over partner identity inside the already fitted passenger model."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.booking_party_matching_d06.export_secondary import NAMES, PROPOSAL
from experiments.booking_party_matching_d06.pairs import manifest, candidate_cells
from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_partner_incumbent import load

ART = ROOT / "artifacts/partner_counterfactual_d06"
REPORT = ROOT / "reports" / ART.name
SOURCE = ART.parent / "booking_party_matching_d06"
SEEDS = (441, 1597, 4219)
ARMS = ("identity", "sham_identity", "seeds", "sham_seeds")


def design(raw, full, g):
    summary = np.full((g.max() + 2, len(NAMES)), np.nan)
    for booking, record in full.items():
        summary[booking] = record.summary
    possible = {}
    for a, b in candidate_cells(full):
        for left, right in ((a, b), (b, a)):
            possible.update((k, right) for k in left)
    with np.load(SOURCE / "pairs.npz") as z:
        links = np.full((2, g.max() + 1), -1, int)
        links[:, z["booking"]] = np.stack([z["real"], z["sham"]])
    tables = []
    for link in links:
        tables.append(pd.concat([raw, pd.DataFrame(summary[link[g]], columns=NAMES)], axis=1))
    return summary, possible, links, tables


def alternatives(raw, q, g, summary, possible, links):
    candidates = [possible.get(k, [-1]) for k in g[q]]
    count = np.array([len(row) for row in candidates])
    offsets = np.r_[0, np.cumsum(count[:-1])]
    repeated = np.repeat(np.arange(len(q)), count)
    partners = np.concatenate(candidates)
    x = pd.concat([raw.iloc[q[repeated]].reset_index(drop=True), pd.DataFrame(summary[partners], columns=NAMES)], axis=1)
    assigned = []
    for link in links:
        matches = np.flatnonzero(partners == link[g[q[repeated]]])
        np.testing.assert_array_equal(repeated[matches], np.arange(len(q)))
        assigned.append(matches)
    return x, count, offsets, assigned


def generate(tag, data):
    raw, y, ids, g, geometry, _ = data
    summary, possible, links, tables = geometry
    t, q = get_rows(tag)
    t = t[np.argsort(ids[t], kind="stable")]
    assert not np.intersect1d(g[t], g[q]).size
    x, count, offsets, assigned = alternatives(raw, q, g, summary, possible, links)
    cats = [k for k in raw if k in CATEGORIES]
    # Match the raw-tree input path used for the scored incumbent exactly.
    raw_train = Pool(raw.iloc[t].to_numpy(dtype=object).tolist(), label=y[t], feature_names=list(raw), cat_features=cats, thread_count=1)
    raw_train.set_group_id(g[t].tolist())
    raw_query = Pool(raw.iloc[q].to_numpy(dtype=object).tolist(), feature_names=list(raw), cat_features=cats, thread_count=1)
    trains = [Pool(table.iloc[t], y[t], cat_features=cats, group_id=g[t], thread_count=1) for table in tables]
    queries = Pool(x, cat_features=cats, thread_count=1)
    probs = np.empty((len(SEEDS), 5, len(q)))
    for i, seed in enumerate(SEEDS):
        settings = dict(SETTINGS, thread_count=1, random_seed=seed)
        raw_model = CatBoostClassifier(**settings).fit(raw_train)
        probs[i, 0] = raw_model.predict_proba(raw_query, thread_count=1)[:, 1]
        for j, train in enumerate(trains):
            model = CatBoostClassifier(**settings).fit(train)
            actual = model.predict_proba(queries, thread_count=1)[:, 1]
            probs[i, 1 + j * 2] = actual[assigned[j]]
            probs[i, 2 + j * 2] = np.add.reduceat(actual, offsets) / count
            np.testing.assert_array_equal(probs[i, 1 + j * 2, count == 1], probs[i, 2 + j * 2, count == 1])
    if tag == "full":
        with np.load(ART.parent / PROPOSAL / "prediction_packet.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            np.testing.assert_array_equal(z["old"], probs[0, 0])
            np.testing.assert_array_equal(z["new"], probs[0, 1])
    else:
        with np.load(SOURCE / (tag + ".npz")) as a, np.load(ART.parent / "catboost_cabin_graph_d06" / (tag + ".npz")) as b:
            np.testing.assert_array_equal(a["ids"], ids[q])
            np.testing.assert_array_equal(a["real"], probs[0, 1])
            np.testing.assert_array_equal(a["sham"], probs[0, 3])
            np.testing.assert_array_equal(b["p"][b["arms"].tolist().index("raw")], probs[0, 0])
    path = ART / (tag + ".npz")
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, q=q, ids=ids[q], t=t, labels=y[t], count=count, p=probs, seeds=SEEDS,
                        protocol=sha256(REPORT / "protocol.json"), pairs=sha256(SOURCE / "pairs.npz"))
    tmp.replace(path)


def forecast(tag, data):
    _, y, ids, _, _, parents = data
    t, q = get_rows(tag)
    path = ART / (tag + ".npz")
    if not path.exists():
        generate(tag, data)
    with np.load(path) as z:
        order = t[np.argsort(ids[t], kind="stable")]
        for k, val in (("t", order), ("labels", y[order]), ("q", q), ("ids", ids[q]), ("seeds", SEEDS),
                       ("protocol", sha256(REPORT / "protocol.json")), ("pairs", sha256(SOURCE / "pairs.npz"))):
            np.testing.assert_array_equal(z[k], val)
        p, count = z["p"], z["count"]
    z = logit(p)
    effects = []
    for j in (1, 3):
        effects.append(.25 * (z[:, j] - z[:, j + 1]).mean(0))
    for j in (1, 3):
        d = z[:, j] - z[:, 0]
        effects.append(.125 * (d[1:].mean(0) - d[0]))
    base = parents[int(tag.startswith("alt"))][q]
    moved = replay(base, .5, expit(effects), 1., 1e-7)
    return q, base, moved, p, count, np.array(effects), sha256(path)


def assess(prefix, data, scope, late):
    y = data[1]
    r = {"files": {}, "folds": {}}
    batches = []
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, moved, p, count, _, r["files"][tag] = forecast(tag, data)
        batches.append((q, base, moved, p, count))
        r["folds"][tag] = [comparison(y[q], base, row)["net"] for row in moved]
        print(tag, r["folds"][tag], flush=True)
    q, base, moved, p, count = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    for name, m in (("overall", np.ones(len(q), bool)), ("later", late[q])):
        r[name] = {arm: comparison(y[q[m]], base[m], moved[i, m]) for i, arm in enumerate(ARMS)}
        r[name]["multiple_possible_partners"] = int((count[m] > 1).sum())
        r[name]["native_identity"] = [comparison(y[q[m]], p[:, j+1].mean(0)[m], p[:, j].mean(0)[m]) for j in (1, 3)]
        r[name]["individual_seed_increments"] = [comparison(y[q[m]], base[m], replay(base[m], p[i, 0, m], p[i, 1, m], .25, 1e-7)) for i in range(3)]
    return r


def main():
    raw, y, g, ids = load_manifest()
    for col in CATEGORIES:
        raw[col] = raw[col].fillna("?").astype(str)
    full, _, _, group, rows = manifest(ROOT)
    np.testing.assert_array_equal(rows, ids)
    np.testing.assert_array_equal(group, g)
    order, labels, parent, known, late = load()
    _, _, alt, all_rows, _ = load(alternate=True)
    np.testing.assert_array_equal(ids, order)
    np.testing.assert_array_equal(y, labels)
    data = raw, y, ids, g, design(raw, full, g), (parent, alt)
    r = {"protocol": sha256(REPORT / "protocol.json"), "reference": "59446939"}
    q, base, full_p, _, _, effects, r["full_packet"] = forecast("full", data)
    r["test_changes"] = dict(zip(ARMS, ((full_p >= .5) != (base >= .5)).sum(1).tolist(), strict=True))
    for prefix, scope in (("fold", known), ("alt", all_rows)):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    r["eligible"] = []
    for i in (0, 2):
        arm = ARMS[i]
        h, v = (r[k]["overall"][arm]["net"] for k in ("fold", "alt"))
        if min(h, v) >= 0 and h + v > 0 and r["fold"]["later"][arm]["net"] >= 0 and r["test_changes"][arm]:
            r["eligible"].append(arm)
    for arm in r["eligible"]:
        i = ARMS.index(arm)
        freeze(ids[q], base, np.full(len(q), .5), expit(effects[i]), full_p[i], r,
               version="rank_first_partner_" + arm, weight=1.)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    ART.mkdir(exist_ok=True)
    with threadpool_limits(1):
        main()
