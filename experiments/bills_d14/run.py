"""Two service interventions under outer booking isolation.

1. Exchange a pair of apparently similar services on Earth, using an invariant
   training set and averaging original and exchanged inference.
2. Fit a student to all five possible single-charge omissions per intact receipt
   to measure the difference between incomplete reports and actual zeros.
The intervention, coverage, and strengths are compared adaptively.
"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from threadpoolctl import threadpool_limits

from experiments.challenge_d13.readout import setup, stats
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_index_directions_d05.run import FEES, get_rows
from online_iteration_d11 import odds

ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "artifacts" / "bills_d14"


def table(ids, *, frame=None):
    df = frame
    if df is None:
        df, _, _, check = load_manifest()
        np.testing.assert_array_equal(ids, check)
    bills = df[FEES].to_numpy()
    demo = pd.get_dummies(df.drop(columns=FEES + ["TotalPaid"]), dummy_na=True, dtype=float)
    return np.c_[bills, bills.sum(1), demo.to_numpy(dtype=float)]


def swap(x, i, j):
    result = x.copy()
    result[:, [i, j]] = result[:, [j, i]]
    return result


def model(x, y, seed):
    return CatBoostClassifier(
        iterations=235,
        depth=6,
        learning_rate=0.065,
        l2_leaf_reg=5,
        random_seed=seed,
        thread_count=2,
        verbose=False,
        allow_writing_files=False,
    ).fit(x, y)


def prediction(m, x):
    return m.predict(x, prediction_type="RawFormulaVal", thread_count=2)


def study(tag, x, s, seed=1401):
    ids, groups, y, *_, gates = s
    t, q = get_rows(tag) if isinstance(tag, str) else tag
    assert not np.isin(groups[t], groups[q]).any()
    assert np.max(t) < len(y)
    base = model(x[t], y[t], seed)
    raw = prediction(base, x[q])
    estimates = {}
    for key, i, j in [("leisure", 3, 4), ("retail", 1, 2)]:
        use = t[gates["earth"][t]]
        mask = gates["earth"][q] & gates["pay"][q]
        train = np.r_[x[t], swap(x[use], i, j)]
        augmented = model(train, np.r_[y[t], y[use]], seed)
        cf = swap(x[q], i, j)
        a, b = prediction(augmented, x[q]), prediction(augmented, cf)
        estimates[key + "_aug"] = mask * (0.5 * (a + b) - raw)
        estimates[key + "_cf"] = mask * (prediction(base, cf) - raw) * 0.5
    # Remove one entry and the derived total from complete examples. Train
    # a separate student with one binary missingness indicator per omitted fee.
    observed = t[np.isfinite(x[t, 5])]
    repeated = np.repeat(x[observed], 5, axis=0)
    repeated[np.arange(len(repeated)), np.arange(len(repeated)) % 5] = np.nan
    repeated[:, 5] = np.nan
    use = np.isnan(x[q, :5]).sum(1) == 1
    z = np.zeros(len(q))

    def masked(a):
        return np.c_[a[:, :5], a[:, 6:], np.isnan(a[:, :5]), np.nansum(a[:, :5], axis=1)]

    m = model(masked(repeated), np.repeat(y[observed], 5), seed)
    z[use] = prediction(m, masked(x[q[use]])) - raw[use]
    estimates["censor"] = z
    estimates["censor_pay"] = z * gates["pay"][q]
    estimates["censor_zero"] = z * gates["zero"][q]
    return q, estimates


def combine(arms):
    def support(a, b):
        return np.where(a * b > 0, np.sign(a) * np.minimum(abs(a), abs(b)), 0.0)

    for key in ("leisure", "retail"):
        a, b = arms[key + "_aug"], arms[key + "_cf"]
        arms[key + "_both"] = support(a, b)
    arms["exchange"] = arms["leisure_both"] + arms["retail_both"]
    return arms


def run(s):
    ids, _, y, current, _, _, anchors, gates = s
    OUT.mkdir(exist_ok=True, parents=True)
    n = len(y)
    x = table(ids)
    result = {}
    for tag in ["full"] + [f"{p}{k}" for p in ("fold", "alt") for k in range(5)]:
        path = OUT / f"{tag}.npz"
        if path.exists():
            with np.load(path) as z:
                q = z["q"]
                arms = {k: z[k] for k in z.files if k != "q"}
        else:
            q, arms = study(tag, x, s)
            np.savez_compressed(path, q=q, **arms)
        for name, v in combine(arms).items():
            arrays = result.setdefault(name, {k: np.full(len(ids), np.nan) for k in ("fold", "alt")})
            arrays["alt" if tag.startswith("alt") else "fold"][q] = v
        print(tag, flush=True)
    screening = {}
    for name, arrays in result.items():
        for part in ("fold", "alt"):
            np.testing.assert_array_equal(np.isfinite(arrays[part][:n]), anchors[part][2])
        screening[name] = {str(weight): stats(s, arrays, weight) for weight in [0.125, 0.25, 0.5]}
        if name in ("censor_pay", "retail_both", "exchange"):
            screening[name].update({str(weight): stats(s, arrays, weight) for weight in [0.4, 0.6, 0.8, 1.0]})
    return result, screening


def export(s, result, screening):
    ids, groups, y, current, held, views, anchors, _ = s
    n = len(y)
    hashes = {
        json.loads(f.read_text()).get("file_sha256")
        for f in (ROOT / "reports").glob("*/online_attempts/*.json")
    }
    report = dict(
        reference="59789584",
        selection="Adaptive comparison of ten variants and three strengths. "
        "Additional sensitivity study for three retained arms. Both chosen at 0.6 after review. "
        "All three validation summaries reuse prior data. Absolute log-likelihood gains are sums.",
        screening=screening,
        candidates={},
    )
    selected = {}
    for name in ("censor_pay", "retail_both"):
        a = result[name]
        weight = 0.6
        packet = dict(
            ids=ids[n:], delta=weight * a["fold"][n:], fold=weight * a["fold"][:n], alt=weight * a["alt"][:n]
        )
        path = OUT / f"{name}.npz"
        np.savez_compressed(path, **packet)
        with np.load(path) as z:
            for k, values in packet.items():
                np.testing.assert_array_equal(z[k], values)
            assert np.isfinite(z["delta"]).all() and z["delta"].shape == (4277,)
            assert z["fold"].shape == z["alt"].shape == (8693,)
            restored = dict(fold=np.r_[z["fold"], z["delta"]], alt=z["alt"])
            outcomes = stats(s, restored)
            assert outcomes == screening[name][str(weight)]
            forecasts = odds(current[n:]) + z["delta"] >= 0
            export = pd.DataFrame(dict(PassengerId=z["ids"], Transported=forecasts))
            digest = hashlib.sha256(export.to_csv(index=False).encode()).hexdigest()
            selected[name] = forecasts
        nets = {}
        for part in ("fold", "alt"):
            _, base, mask = anchors[part]
            np.testing.assert_array_equal(np.isfinite(packet[part]), mask)
            nets[part] = []
            for k in range(5):
                q = views[f"{part}{k}"][0]
                old = (base[q] >= 0.5) == y[q]
                new = (odds(base[q]) + packet[part][q] >= 0) == y[q]
                nets[part].append(int(new.sum() - old.sum()))
        record = dict(
            weight=weight,
            metrics=outcomes,
            net_by_fold=nets,
            candidate_csv_sha256=digest,
            duplicate=digest in hashes,
        )
        report["candidates"][name] = record
        hashes.add(digest)
        print(name, record, flush=True)
    report["overlapping_changes"] = int(
        np.sum(
            (selected["censor_pay"] != (current[n:] >= 0.5))
            & (selected["retail_both"] != (current[n:] >= 0.5))
        )
    )
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print("Overlap", report["overlapping_changes"])
    for tag in ["full"] + [f"{p}{k}" for p in ("fold", "alt") for k in range(5)]:
        (OUT / f"{tag}.npz").unlink(missing_ok=True)


if __name__ == "__main__":
    with threadpool_limits(2):
        s = setup()
        export(s, *run(s))
