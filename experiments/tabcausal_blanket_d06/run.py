"""Use a pretrained structure estimator to weight the next predictive tree."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits
from experiments.author_ensemble_forecasts_d05.run import references
from experiments.booking_graph_variation_d05.export_tied_mean import load_members
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES, SETTINGS
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import get_rows
from experiments.tabcausal_blanket_d06.fetch import ART, REPORT, MODEL, DIGEST
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256

ARMS = ("real", "reversed", "shuffled")


def graph_input(raw, rows, y, rng):
    matrix = np.empty((len(rows), raw.shape[1] + 1, 2), dtype=np.float32)
    matrix[:, :, 1] = 0
    for j, col in enumerate(raw):
        values = raw[col].iloc[rows]
        if col in CATEGORIES:
            levels = rng.permutation(sorted(values.dropna().unique()))
            v = values.map({s: k for k, s in enumerate(levels)}).to_numpy(float, na_value=np.nan)
        else:
            v = values.to_numpy(float)
            if col in FEES:
                v = np.log1p(v)
        matrix[:, j, 0] = np.where(np.isfinite(v), v, 1e8)
    matrix[:, -1, 0] = y[rows]
    return matrix


def graphs(raw, y, group, cells, t):
    assert sha256(MODEL) == DIGEST
    rng = np.random.default_rng(61301)
    permuted = rng.permutation(t)
    _, first = np.unique(group[permuted], return_index=True)
    panels = rng.permutation(permuted[first])[:1024].reshape(4, 256)
    assert len(np.unique(group[panels])) == panels.size
    inputs = []
    for rows in panels:
        x = graph_input(raw, rows, y, rng)
        sham = x.copy()
        for k in np.unique(cells[rows]):
            mask = cells[rows] == k
            sham[mask, -1, 0] = rng.permutation(x[mask, -1, 0])
        assert np.any(x[:, -1, 0] != sham[:, -1, 0])
        inputs.append(np.stack([x, sham]))
    # Torch and the compiled tree learner link different OpenMP runtimes on macOS.
    with TemporaryDirectory(dir=ART) as tmp:
        folder = Path(tmp)
        np.save(folder / "input.npy", inputs)
        subprocess.run([ROOT / ".venv-tabpfn/bin/python", "-B", Path(__file__).with_name("worker.py"), folder], check=True)
        matrices = np.load(folder / "output.npy")
        permuted = np.load(folder / "permuted.npy")
    return panels, matrices, permuted


def blanket(graph):
    incident = np.maximum(graph[:-1, -1], graph[-1, :-1])
    shared = np.sqrt(graph[:-1, :-1] * graph[-1, :-1][None, :])
    np.fill_diagonal(shared, 0)
    return np.maximum(incident, shared.max(1))


def split_weights(graph):
    rank = rankdata(blanket(graph))
    return np.exp2(2 * (rank - 1) / (len(rank) - 1) - 1)


def fold(tag, data):
    raw, table, y, group, ids, cells, center = data
    t, q = get_rows(tag)
    assert not np.isin(group[t], group[q]).any()
    path = ART / (tag + ".npz")
    signature = sha256(REPORT / "protocol.json")
    if not path.exists():
        panels, matrices, permuted = graphs(raw, y, group, cells, t)
        actual, shuffled = matrices.mean(0)
        weights = np.stack([np.ones(raw.shape[1]), *(split_weights(a) for a in (actual, actual.T, shuffled))])
        p = []
        for w in weights:
            classifier = CatBoostClassifier(**dict(SETTINGS, thread_count=1, feature_weights=w.tolist()))
            classifier.fit(table.iloc[t], y[t], cat_features=[c for c in table if c in CATEGORIES])
            p.append(classifier.predict_proba(table.iloc[q])[:, 1])
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(temp, t=t, q=q, ids=ids[q], training=y[t], panels=panels, matrix=matrices, permuted=permuted,
                            weights=weights, p=p, features=list(raw), protocol=signature, model=DIGEST)
        temp.replace(path)
    with np.load(path) as z:
        for k, v in (("t", t), ("q", q), ("ids", ids[q]), ("training", y[t]), ("features", list(raw)), ("protocol", signature), ("model", DIGEST)):
            np.testing.assert_array_equal(z[k], v)
        assert np.isin(z["panels"], t).all()
        weights, p = z["weights"], z["p"]
    assert np.all((p > 0) & (p < 1))
    base = references(tag, ids, y, center)["four_model"] if tag.startswith("alt") else center[q]
    moved = replay(base, p[0], p[1:], .25, 1e-7)
    return q, base, p, moved, weights, sha256(path)


def assess(prefix, data, scope, late):
    y = data[2]
    r = {"folds": {}, "files": {}}
    batches = []
    for k in (4, 0, 1, 2, 3):
        tag = f"{prefix}{k}"
        q, base, p, moved, w, r["files"][tag] = fold(tag, data)
        batches.append((q, base, p, moved))
        r["folds"][tag] = {"ranked": [list(data[0])[j] for j in np.argsort(-w[1])],
                           "transfer": {a: comparison(y[q], base, prob)["net"] for a, prob in zip(ARMS, moved)}}
        print(tag, r["folds"][tag]["transfer"], flush=True)
    q, base, p, moved = (np.concatenate(v, axis=-1) for v in zip(*batches, strict=True))
    np.testing.assert_array_equal(np.sort(q), np.flatnonzero(scope))
    for name, use in (("overall", np.ones(len(q), bool)), ("later", late[q])):
        r[name] = {a: {"native": comparison(y[q[use]], p[0, use], p[j+1, use]),
                       "transfer": comparison(y[q[use]], base[use], moved[j, use])} for j, a in enumerate(ARMS)}
    return r


def main():
    raw, y, group, ids = load_manifest()
    raw = raw.drop(columns=["TotalPaid"])
    order, labels, members, known, late = load_members()
    np.testing.assert_array_equal(order, ids)
    np.testing.assert_array_equal(labels, y)
    table = raw.copy()
    for c in CATEGORIES:
        table[c] = table[c].fillna("?").astype(str)
    _, homes = np.unique(table.HomePlanet, return_inverse=True)
    cells = 2 * homes + (table[FEES].to_numpy() > 0).any(1)
    data = (raw, table, y, group, ids, cells, members.mean(0))
    r = {"protocol": sha256(REPORT / "protocol.json"), "source": sha256(REPORT / "source.json")}
    for prefix, scope in (("fold", known), ("alt", np.ones_like(known))):
        r[prefix] = assess(prefix, data, scope, late)
        (REPORT / (prefix + ".json")).write_text(json.dumps(r[prefix], indent=2) + "\n")
    h, v = (r[prefix]["overall"]["real"]["transfer"]["net"] for prefix in ("fold", "alt"))
    r["eligible"] = (min(h, v) >= 0 and h + v > 0 and r["fold"]["later"]["real"]["transfer"]["net"] >= 0)
    if r["eligible"]:
        q, base, p, moved, _, r["full"] = fold("full", data)
        freeze(ids[q], base, p[0], p[1], moved[0], r, version="rank_first_tabcausal_blanket", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    print("eligible", r["eligible"], flush=True)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
