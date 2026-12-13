"""Estimate the effect of training-order deletions and adding the paid specialist last."""

import hashlib
import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.roster_cells_d14.audit import audit
from experiments.roster_cells_d14.deletion import groups
from experiments.roster_cells_d14.worker import OUT, REDUCED, SEED, WEIGHT, split, profiles
from experiments.roster_cells_d14.evaluate import prepare, measure
from experiments.local_d14.evaluate import ART, REPORT, odds, compare, sha256
from experiments.zone_d14.assess import paired
from experiments.zone_d14.paid import masks
from online_iteration_d11 import replay


def predictions(tag, ids, g, y, cell):
    subsets, q = groups(tag, g, cell)
    t, all_q = split(tag)
    assert t.max() < len(y)
    with np.load(OUT / f"{tag}.npz") as z:
        for key, value in dict(
            t=t, labels=y[t], q=all_q, ids=ids[all_q], cell=cell[all_q], weights=WEIGHT
        ).items():
            np.testing.assert_array_equal(z[key], value)
        direct = z["pred"][1, cell[all_q] < 2]
    if tag == "full":
        rows = []
        for item, t in zip(REDUCED, subsets, strict=True):
            with np.load(OUT / f"earth_{item}.npz") as z:
                for key, value in dict(
                    t=t, labels=y[t], q=q, ids=ids[q], cell=cell[q], weights=WEIGHT, seeds=[SEED]
                ).items():
                    np.testing.assert_array_equal(z[key], value)
                rows.append(z["pred"][0])
    else:
        with np.load(OUT / f"delete_{tag}.npz") as z:
            for key, value in dict(q=q, ids=ids[q], cell=cell[q], weights=WEIGHT, seed=SEED).items():
                np.testing.assert_array_equal(z[key], value)
            for j, t in enumerate(subsets):
                np.testing.assert_array_equal(z[f"t{j}"], t)
                np.testing.assert_array_equal(z[f"labels{j}"], y[t])
            rows = z["p"]
    pred = np.vstack([direct, rows])
    assert pred.shape == (5, len(q)) and np.all((pred > 0) & (pred < 1))
    return q, odds(pred)


def collect(key, ids, g, y, cell, base, parts):
    series = np.full((5, len(base)), np.nan)
    for i in range(1 if key == "test" else len(parts[key])):
        tag = "full" if key == "test" else key + str(i)
        q, p = predictions(tag, ids, g, y, cell)
        if key == "test":
            q = q - len(y)
        else:
            assert np.isin(q, parts[key][i]).all()
        assert np.isnan(series[:, q]).all()
        series[:, q] = p
    active = cell[len(y) :] < 2 if key == "test" else cell[: len(y)] < 2
    np.testing.assert_array_equal(np.isfinite(series).all(0), active & np.isfinite(base))
    return series


def adjustments(base, series):
    # Agreement is evaluated on the final half-step decision, not on the
    # specialist alone. The four models delete mutually exclusive orders.
    eta = odds(base)
    full, rest = series[0], series[1:]
    agree = ((rest + eta >= 0) == (full + eta >= 0)).sum(0)
    gap = full - eta
    mean = rest.mean(0)
    se = np.sqrt(3) * rest.std(0)
    shifts = {
        "20": 0.5 * gap,
        "three": 0.5 * gap * (agree >= 3),
        "four": 0.5 * gap * (agree == 4),
        "mean": 0.5 * (series.mean(0) - eta),
        "shrink": 0.5 * np.sign(gap) * np.maximum(0, abs(gap) - se),
        "jackknife": 0.5 * (gap + 3 * (full - mean)),
        "direct": gap,
    }
    return {k: np.where(np.isfinite(full), v, 0.0) for k, v in shifts.items()}


def trial(g, y, base, delta, folds):
    row = measure(y, base, delta, folds)
    row["orders"] = paired(g, y, base, np.where(np.isfinite(base), delta, np.nan))
    return row


def subset_metrics(y, base, series):
    eta = odds(base)
    flip = (eta + series >= 0) != (eta >= 0)
    valid = np.isfinite(series[0])
    support = flip[1:].sum(0)
    stats = []
    for agree in range(5):
        q = np.flatnonzero(valid & flip[0] & (support == agree))
        fixed = int(((base[q] >= 0.5) != y[q]).sum())
        stats.append([fixed, int(len(q) - fixed)])
    return stats


def prior_shifts(key, ids, y, base, region, up, folds):
    n = len(y)
    bill = np.zeros(len(base))
    if key == "fresh":
        for k, q in enumerate(folds):
            with np.load(ART / f"replication_d14/fold{k}.npz") as z:
                np.testing.assert_array_equal(z["q"], q)
                np.testing.assert_array_equal(z["ids"], ids[q])
                bill[q] = z["bills"]
    else:
        for name in ("retail_both", "censor_pay"):
            with np.load(ART / f"bills_d14/{name}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                bill += z["delta" if key == "test" else key]
    gap = odds(region) - odds(base)
    active = up[n:] if key == "test" else up[:n]
    return {
        "01": bill,
        "11": 0.75 * active * np.maximum(gap, 0.0),
        "12": bill + 0.75 * active * np.maximum(gap - bill, 0.0),
    }


def join(eta, first, series):
    full = series[0]
    adjusted = eta + first
    # Take half of the remaining gap, or change only those decisions for
    # which the first candidate retained the original classification.
    remaining = np.where(np.isfinite(full), 0.5 * (full - adjusted), 0.0)
    untouched = (eta >= 0) == (adjusted >= 0)
    selected = untouched & np.isfinite(full) & ((eta + full >= 0) != (eta >= 0))
    overlay = np.where(selected, 0.5 * (full - eta) - first, 0.0)
    return dict(remaining=remaining, overlay=overlay)


def benchmark(g, y, base, series, folds, prior):
    row = dict(support=subset_metrics(y, base, series), variants={}, after={})
    shifts = adjustments(base, series)
    current = expit(odds(base) + shifts["20"])
    ok = np.flatnonzero(np.isfinite(base))
    for name, v in shifts.items():
        result = trial(g, y, base, v, folds)
        result["relative_to_20"] = compare(y, current, v - shifts["20"], ok)
        row["variants"][name] = result
    ref = row["variants"]["20"]
    assert np.sum(row["support"], axis=0).tolist() == [ref["fixed"], ref["harmed"]]
    for label, first in prior.items():
        adjusted = expit(odds(base) + first)
        method = join(odds(base), first, series)
        method["four_remaining"] = adjustments(adjusted, series)["four"]
        row["after"][label] = {k: trial(g, y, adjusted, v, folds) for k, v in method.items()}
    return row


def test_summary(ids, base, series, prior):
    eta = odds(base)
    shifts = adjustments(base, series)
    test = ART / "local_d14/shortlist"
    before = base >= 0.5
    history = np.zeros(len(base), bool)
    for i in range(1, 21):
        (path,) = test.glob(f"{i:02}_*.csv")
        csv = pd.read_csv(path)
        np.testing.assert_array_equal(csv.PassengerId, ids)
        if i <= 19:
            history |= csv.Transported.to_numpy() != before
        num = f"{i:02}"
        if num in prior or num == "20":
            v = shifts[num] if num == "20" else prior[num]
            np.testing.assert_array_equal(csv.Transported, eta + v >= 0)
    assert history.sum() == 122
    result = dict(variants={}, after={})
    full = eta + shifts["20"] >= 0
    for name, v in shifts.items():
        new = eta + v >= 0
        flip = new != before
        result["variants"][name] = dict(
            changed=int(flip.sum()), new=int((flip & ~history).sum()), diff_20=int((new != full).sum())
        )
    for label, first in prior.items():
        baseline = eta + first
        method = join(eta, first, series)
        method["four_remaining"] = adjustments(expit(baseline), series)["four"]
        result["after"][label] = {}
        for name, v in method.items():
            final = baseline + v >= 0
            flip = final != (baseline >= 0)
            undo = flip & ((baseline >= 0) != before)
            result["after"][label][name] = dict(
                changed=int(flip.sum()), undo=int(undo.sum()), changed_from_root=int((final != before).sum())
            )
    return result


def overlay_options(ids, base, series, prior):
    """Bind possible follow-ups to existing packets, without creating extra files."""
    from experiments.local_d14.shortlist import archive

    existing = set(archive(ids))
    directory = ART / "local_d14/shortlist"
    for path in directory.glob("*.csv"):
        if int(path.name[:2]) <= 20:
            existing.add(sha256(path))
    results = {}
    eta = odds(base)
    specialist = eta + adjustments(base, series)["20"]
    new = (specialist >= 0) != (eta >= 0)
    applicable = np.isfinite(series[0])
    for number, paid in [
        (1, "01"),
        (5, None),
        (6, "01"),
        (11, "11"),
        (12, "12"),
        (13, "11"),
        (14, "12"),
        (16, None),
        (17, "01"),
        (18, "11"),
        (19, "12"),
    ]:
        (path,) = directory.glob(f"{number:02d}_*.csv")
        name = "proposal_d14_" + path.stem[3:]
        source = ART / name / "prediction_packet.npz"
        with np.load(source) as z:
            np.testing.assert_array_equal(z["ids"], ids)
            old = odds(replay(z))
        np.testing.assert_array_equal(old >= 0, pd.read_csv(path).Transported)
        previous = (old >= 0) != (eta >= 0)
        component = eta + prior[paid] if paid else eta
        np.testing.assert_allclose(old[applicable], component[applicable], rtol=0, atol=1e-9)
        joined = old + join(eta, old - eta, series)["overlay"]
        np.testing.assert_array_equal((joined >= 0) != (eta >= 0), previous | new)
        frame = pd.DataFrame(dict(PassengerId=ids, Transported=joined >= 0))
        digest = hashlib.sha256(frame.to_csv(index=False).encode()).hexdigest()
        assert digest not in existing
        existing.add(digest)
        results[name] = dict(
            prior_sha256=sha256(path),
            added=int((new & ~previous).sum()),
            changes=int((previous | new).sum()),
            result_sha256=digest,
        )
    return results


def evaluate():
    ids, g, y, x, refs, parts, region = prepare()
    _, refs["rerouted"] = audit()
    cell, _ = profiles(x, g)
    up = masks(ids)[0]
    n = len(y)
    old = json.loads((REPORT / "roster_cells.json").read_text())
    assert old["candidate"]["name"] == "proposal_d14_roster_earth"
    record = dict(
        reference="59789584",
        candidate="20_roster_earth",
        design="Inside each training fold, split unique booking IDs using the same fixed label-free shuffle as for deployment and remove each quarter in turn. Two contexts per split. Full uses the existing test fits. All partitions used in prior development.",
        caveat="Original fold reference has a historical cross-partition calibration path. Rerouted only replaces the calibration offset. Strong and causal use the complete four-fold replay without historical inputs.",
        support="Pairs of fixed and harmed cases for candidate 20, from zero to four matching decisions in reduced refits. Count after the half step.",
        variants="Three and four restrict 20 to the minimum count of matching decisions. Mean averages full and deletion logits. Shrink reduces the gap by one deletion standard error. Jackknife uses 4 times full minus 3 times the reduced mean. Direct replaces the base.",
        after="Incremental to 01, 11 or 12. Remaining transfers half the residual specialist logit gap. Overlay uses 20 only for additional decisions. Four_remaining requires agreement in all four reduced fits on the new base.",
        panels={},
    )
    for key, panels in [
        ("fresh", ["strong", "causal", "fresh"]),
        ("alt", ["alt"]),
        ("fold", ["fold", "rerouted"]),
        ("test", ["test"]),
    ]:
        series = collect(key, ids, g, y, cell, refs[key], parts)
        for label in panels:
            base = refs[label]
            folds = parts.get(key)
            prior = prior_shifts(key, ids, y, base, region[key], up, folds)
            if key == "test":
                record["test"] = test_summary(ids[n:], base, series, prior)
                continue
            row = benchmark(g, y, base, series, folds, prior)
            prev = old["specialists"]["by_reference"][label]["earth"]
            for col in ["fixed", "harmed", "net", "log_gain", "fold_net"]:
                assert row["variants"]["20"][col] == prev[col]
            print(
                label,
                {k: v["net"] for k, v in row["variants"].items()},
                {k: [v["net"] for v in a.values()] for k, a in row["after"].items()},
                flush=True,
            )
            record["panels"][label] = row
    record["unscheduled_overlays"] = overlay_options(ids[n:], refs["test"], series, prior)
    print("test counts", record["test"]["variants"]["20"], len(record["unscheduled_overlays"]))
    files = [OUT / f"delete_{k}{j}.npz" for k, indices in parts.items() for j in range(len(indices))]
    record["deletions"] = dict(
        folds=len(files), fits=8 * len(files), sha256={p.name: sha256(p) for p in files}
    )
    assert len(files) == 14
    info = old["specialists"]["earth_drop_quarter"]
    for key, minimum in (("three", 3), ("four", 4)):
        assert sum(info["retained"][minimum:]) == record["test"]["variants"][key]["changed"]
    with np.load(ART / old["candidate"]["name"] / "prediction_packet.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(z["parent"], refs["test"])
        np.testing.assert_allclose(
            replay(z), expit(odds(refs["test"]) + adjustments(refs["test"], series)["20"]), rtol=0, atol=1e-12
        )
    (REPORT / "roster_stability.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        evaluate()
