"""Project native log odds on a two-dimensional fixed-budget receipt surface."""
import json
import sys
from hashlib import sha256 as digest_bytes
from itertools import combinations, product
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import numpy as np
from scipy.optimize import LinearConstraint, minimize
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.independent_booking_partition_d05.compare import compare
from experiments.receipt_index_directions_d05.run import FEES, get_rows
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "receipt_monotone_paths_d06"
REPORT = ROOT / "reports" / OUT.name
EDGES = list(product((0, 3, 4), (1, 2)))
GRID = np.array(list(product((-1, 0, 1), repeat=2)))
METHODS = ("two_axes", "wrong_direction", "one_or_two_axes", "separate_axes")
SHUFFLE = np.arange(9)
OFF_CENTER = np.delete(SHUFFLE, 4)
SHUFFLE[OFF_CENTER] = np.random.default_rng(20261206).permutation(OFF_CENTER)


def path(bill):
    """Choose two feasible transfers, or the largest single transfer if necessary."""
    available = [e for e in EDGES if bill[e[0]] > 1 and bill[e[1]] > 1]
    pairs = list(combinations(available, 2)) + [(e,) for e in available]
    rank = (0, 0, 0)
    best = np.zeros((2, 5), int)
    for edges in pairs:
        degree = np.bincount(np.array(edges).ravel(), minlength=5)
        axes = np.zeros_like(best)
        steps = []
        for k, (i, j) in enumerate(edges):
            room = min((bill[i] - 1) // degree[i], (bill[j] - 1) // degree[j])
            if room < 1:
                break
            step = max(1, room // 2)
            axes[k, i], axes[k, j] = -step, step
            steps.append(step)
        if len(steps) == len(edges):
            candidate = (len(edges), min(steps), sum(steps))
            if candidate > rank:
                rank, best = candidate, axes
    return best


def intersections():
    # Down-sets are described by three non-increasing row lengths.
    lower = []
    for lengths in product(range(4), repeat=3):
        if lengths[0] >= lengths[1] >= lengths[2] and lengths[1] >= 2:
            lower.append((np.arange(3) < np.array(lengths)[:, None]).ravel())
    lower = np.array(lower)
    upper = lower[:, ::-1]
    keep = lower[:, None] & upper[None, :]
    assert keep[:, :, 4].all()
    return keep / keep.sum(axis=2, keepdims=True)


POSET = intersections()


def center(z):
    values = z @ POSET.reshape(-1, 9).T
    values = values.reshape(len(z), *POSET.shape[:2])
    low_high = values.max(axis=2).min(axis=1)
    np.testing.assert_allclose(low_high, values.min(axis=1).max(axis=1), atol=1e-12)
    return low_high


def project_lines(z):
    # Exact one-dimensional PAVA at the middle of a three-point line.
    def middle(x):
        averages = np.stack([x[:, :2].mean(1), x.mean(1), x[:, 1], x[:, 1:].mean(1)], axis=1)
        return np.minimum(averages[:, [0, 2]].max(1), averages[:, [1, 3]].max(1))

    return (middle(z[:, [1, 4, 7]]) + middle(z[:, [3, 4, 5]])) / 2


def selfcheck():
    indices = np.arange(9).reshape(3, 3)
    edges = [(a.ravel(), b.ravel()) for a, b in ((indices[:-1], indices[1:]), (indices[:, :-1], indices[:, 1:]))]
    A = np.concatenate([np.eye(9)[b] - np.eye(9)[a] for a, b in edges])
    constraint = LinearConstraint(A, 0, np.inf)
    for z in np.random.default_rng(191).normal(size=(12, 9)):
        sol = minimize(lambda x: (0.5 * np.sum((x-z)**2), x-z), np.zeros(9), jac=True,
                       constraints=[constraint], method="SLSQP", options={"ftol": 1e-12})
        assert sol.success, sol.message
        np.testing.assert_allclose(sol.x[4], center(z[None])[0], atol=2e-7)


def archive(tag):
    if tag.startswith("alt"):
        return ART / "independent_booking_partition_d05" / f"fold{tag[3:]}.npz"
    return ART / "booking_surname_origin_d05" / f"{tag}_refit_tree.npz"


def worker(tag):
    from catboost import CatBoostClassifier
    from experiments.catboost_single_missing_d03.run import CATEGORIES, SETTINGS, load_manifest

    x, y, groups, ids = load_manifest()
    for col in CATEGORIES:
        x[col] = x[col].fillna("__MISSING__").astype(str)
    t, q = get_rows(tag)
    assert not np.isin(groups[t], groups[q]).any()
    src = archive(tag)
    with np.load(src) as z:
        for key, seq in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], seq)
        expected = z["tree"] if tag.startswith("alt") else z["p"][0, 0]
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        read(tag, ids, y, t, q)
        return
    model = CatBoostClassifier(**{**SETTINGS, "thread_count": 1})
    model.fit(x.iloc[t], y[t], cat_features=[c for c in x if c in CATEGORIES])
    score = model.predict(x.iloc[q], prediction_type="RawFormulaVal", thread_count=1)
    np.testing.assert_allclose(expit(score), expected, rtol=0, atol=1e-12)
    amounts = x.iloc[q][FEES].to_numpy()
    axes = np.zeros((len(q), 2, 5), int)
    for i in np.flatnonzero(np.isfinite(amounts).all(1)):
        bill = amounts[i].astype(int)
        np.testing.assert_array_equal(bill, amounts[i])
        axes[i] = path(bill)
    dims = (axes != 0).any(axis=2).sum(axis=1)
    ix = np.flatnonzero(dims)
    assert (np.linalg.matrix_rank(axes[ix]) == dims[ix]).all()
    receipts = amounts[ix, None, :] + GRID @ axes[ix]
    np.testing.assert_array_equal(receipts[:, 4], amounts[ix])
    np.testing.assert_array_equal(receipts.sum(2), np.broadcast_to(amounts[ix].sum(1)[:, None], receipts.shape[:2]))
    assert np.all(receipts >= 0) and np.all((receipts > 0) == (amounts[ix, None] > 0))
    counter = x.iloc[np.repeat(q[ix], 9)].copy()
    counter[FEES] = receipts.reshape(-1, 5)
    surface = model.predict(counter, prediction_type="RawFormulaVal", thread_count=1).reshape(-1, 9)
    np.testing.assert_allclose(surface[:, 4], score[ix], rtol=0, atol=1e-12)
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, t=t, q=q, ids=ids[q], labels=y[t], score=score, ix=ix, dims=dims,
                        axes=axes[ix], surface=surface, protocol=sha256(REPORT / "protocol.json"), source=sha256(src))
    tmp.replace(dest)
    print(tag, np.bincount(dims, minlength=3).tolist(), flush=True)


def read(tag, ids, y, t, q):
    with np.load(OUT / f"{tag}.npz") as z:
        for key, seq in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], seq)
        assert z["source"].item() == sha256(archive(tag)) and z["protocol"].item() == sha256(REPORT / "protocol.json")
        score, ix, dims, surface = (z[key] for key in ("score", "ix", "dims", "surface"))
    scores = np.broadcast_to(score, (len(METHODS), 2, len(q))).copy()
    real, reverse, sham = (center(s) for s in (surface, surface[:, ::-1], surface[:, SHUFFLE]))
    separate = project_lines(surface)
    two = dims[ix] == 2
    for j, signal in enumerate((real, reverse, real, separate)):
        use = np.ones(len(ix), bool) if j == 2 else two
        scores[j, :, ix[use]] = np.column_stack([signal[use], sham[use]])
    return np.tile(expit(score), (len(METHODS), 1)), expit(scores)


def summarize(tags):
    summary = {k: 0 for k in ("rows", "one_axis", "two_axes", "violate", "projected", "distinct_from_separate")}
    for tag in tags:
        with np.load(OUT / f"{tag}.npz") as z:
            dims, ix, s = z["dims"], z["ix"], z["surface"]
        v = s[dims[ix] == 2]
        changed = center(v)
        grid = v.reshape(-1, 3, 3)
        violates = (np.diff(grid, axis=1) < -1e-10).any(axis=(1, 2)) | (np.diff(grid, axis=2) < -1e-10).any(axis=(1, 2))
        for key, number in (("rows", len(dims)), ("one_axis", (dims == 1).sum()), ("two_axes", len(v)),
                            ("violate", violates.sum()), ("projected", (abs(changed-v[:, 4]) > 1e-9).sum()),
                            ("distinct_from_separate", (abs(changed-project_lines(v)) > 1e-9).sum())):
            summary[key] += int(number)
    return summary


def report():
    ids, y, parent, known, late = load_booking_conformity()
    historical = compare(ids, y, parent, known, late, read, METHODS)

    def passes(result):
        primary = result["overall"]["two_axes"]
        wrong = result["overall"]["wrong_direction"]["real"]
        return primary["real"]["transfer"]["net"] > max(0, primary["sham"]["transfer"]["net"], wrong["transfer"]["net"])

    native = historical["overall"]["two_axes"]["real"]["native"]
    repeat = (passes(historical) and historical["later"]["two_axes"]["real"]["transfer"]["net"] >= 0
              and (native["net"] > 0 or native["after_log_loss"] < native["before_log_loss"]))
    result = dict(protocol=sha256(REPORT / "protocol.json"), historical=historical, historical_coverage=summarize(
        [f"fold{k}" for k in range(5)]), repeat=bool(repeat), eligible=False)
    if all((OUT / f"alt{k}.npz").exists() for k in range(5)):
        alt = compare(ids, y, parent, known, late, read, METHODS, True)
        result.update(alternative=alt, eligible=bool(repeat and passes(alt)))
    if result["eligible"] and (OUT / "full.npz").exists():
        t, q = get_rows("full")
        old, new = read("full", ids, y, t, q)
        p = replay(parent[q], old[0], new[0, 0], .25, 1e-7)
        result["test_coverage"] = summarize(["full"])
        import pandas as pd

        csv = pd.DataFrame(dict(PassengerId=ids[q], Transported=p >= .5)).to_csv(index=False).encode()
        digest = digest_bytes(csv).hexdigest()
        receipts = [json.loads(path.read_text()) for path in (ROOT / "reports").glob("*/online_attempts/*.json")]
        result["test_csv_sha256"] = digest
        result["duplicate_receipts"] = [r.get("submission_ref") for r in receipts if r.get("file_sha256") == digest]
        if not result["duplicate_receipts"]:
            freeze(ids[q], parent[q], old[0], new[0, 0], p, result,
                   version="rank_first_receipt_monotone_paths", weight=.25)
    (REPORT / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["historical_coverage"], result["repeat"], result["eligible"], flush=True)
    return result


if __name__ == "__main__":
    selfcheck()
    OUT.mkdir(exist_ok=True)
    with threadpool_limits(1):
        for tag in sys.argv[1:]:
            if tag == "report":
                report()
            else:
                worker(tag)
