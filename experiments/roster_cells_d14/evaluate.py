"""Use complete four-fold predictions to check each planned decision.

All folds have been used in development. No legacy prediction enters either
the four-fold predictors or their adjustments. Rerouting the calibration
offset alone is a sensitivity check on the historical replay.
"""

import json
from shutil import copyfile
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.roster_cells_d14.audit import audit
from experiments.roster_cells_d14.worker import (
    OUT,
    SEED,
    SECOND,
    WEIGHT,
    REDUCED,
    indices,
    split,
    profiles,
    load_manifest,
)
from experiments.cabin_party_d14.worker import eligible
from experiments.cabin_party_d14.evaluate import read
from experiments.local_d14.evaluate import ART, REPORT, odds, compare
from experiments.local_d14.overlap import shortlist
from experiments.local_d14.shortlist import archive
from kaggle_workflow import sha256
from online_iteration_d11 import freeze
from experiments.earth_d14.worker import paying
from experiments.earth_d14.evaluate import views as earth_views
from experiments.replication_d14.run import split as partition
from experiments.zone_d14.paid import fresh, masks
from experiments.zone_d14.regional import routed_predictions
from experiments.zone_d14.run import data, graph
from experiments.zone_d14.random_effect import integrated
from experiments.zone_d14.assess import paired


def measure(y, base, delta, parts):
    rows = np.flatnonzero(np.isfinite(base))
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), rows)
    assert np.isfinite(delta[rows]).all()
    row = compare(y, base, delta, rows)
    row["fold_net"] = [compare(y, base, delta, q)["net"] for q in parts]
    assert sum(row["fold_net"]) == row["net"]
    return row


def schedule(base, regional, bill, up, zone, person):
    eta = odds(base)
    upward = 0.75 * up * np.maximum(odds(regional) - eta, 0)
    later = bill + 0.75 * up * np.maximum(odds(regional) - eta - bill, 0)
    geographic = np.where(np.isfinite(zone), 0.75 * (zone - eta), 0.0)
    individual = np.where(np.isfinite(person), odds(person) - eta, 0.0)
    for v in [geographic, individual]:
        assert not np.any(np.nan_to_num(v * (abs(bill) + abs(upward) + abs(later))))
    return {
        "01": bill,
        "05": geographic,
        "06": bill + geographic,
        "11": upward,
        "12": later,
        "13": upward + geographic,
        "14": later + geographic,
        "16": individual,
        "17": bill + individual,
        "18": upward + individual,
        "19": later + individual,
    }


def schedule_inputs(ids, g, y, x, refs, parts, prefixes):
    n = len(y)
    use = eligible(x)
    party16 = use & (np.bincount(g)[g] > 1)
    up = masks(ids)[0]
    models, allowed, gates = graph(ids, g, 0.5)
    (design, prior), population = models["shared_field"]
    schedule_data = {}
    split4 = partition(g, n)
    for prefix in prefixes:
        is_test = prefix == "test"
        rows = np.arange(n, len(g)) if is_test else np.arange(n)
        bill, zone, person = np.full((3, len(g)), np.nan)
        tags = ["full"] if is_test else [prefix + str(i) for i in range(len(parts[prefix]))]
        if prefix != "fresh":
            bill[rows] = 0.0
            for path in ["retail_both", "censor_pay"]:
                with np.load(ART / f"bills_d14/{path}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[n:])
                    bill[rows] += z["delta" if is_test else prefix]
        for i, tag in enumerate(tags):
            t, q = split(tag)
            assert t.max() < n and not np.intersect1d(g[t], g[q]).size
            if is_test:
                np.testing.assert_array_equal(t, np.arange(n))
                np.testing.assert_array_equal(q, rows)
            else:
                np.testing.assert_array_equal(q, parts[prefix][i])
            if prefix == "fresh":
                np.testing.assert_array_equal(t, np.flatnonzero(split4 != i))
                np.testing.assert_array_equal(q, np.flatnonzero(split4 == i))
                with np.load(ART / f"replication_d14/fold{i}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[q])
                    bill[q] = z["bills"]
            b = q[gates["party"][q]]
            zone[b] = integrated(design, prior, g, t[population[t]], b, y, allowed, False)
            a, v = read((ids, g, y, use), tag)
            take = party16[a] & np.isin(a, q)
            person[a[take]] = v[0, take]
        valid = np.isfinite(refs[prefix])
        for field, scope in [(zone, gates["party"]), (person, party16)]:
            np.testing.assert_array_equal(np.isfinite(field[rows]), valid & scope[rows])
        schedule_data[prefix] = tuple(v[rows] for v in (bill, up, zone, person))
    return schedule_data


def controls(ids, g, y, x, refs, parts, region):
    n = len(y)
    schedule_data = schedule_inputs(ids, g, y, x, refs, parts, ("fold", "fresh", "test"))
    results = {}
    for key, source in [
        ("test", "test"),
        ("fold", "fold"),
        ("rerouted", "fold"),
        ("fresh", "fresh"),
        ("strong", "fresh"),
        ("causal", "fresh"),
    ]:
        base = refs[key]
        d = schedule(base, region[source], *schedule_data[source])
        if key == "test":
            for label, delta in d.items():
                (path,) = (ART / "local_d14/shortlist").glob(label + "_*.csv")
                csv = pd.read_csv(path)
                np.testing.assert_array_equal(ids[n:], csv.PassengerId)
                np.testing.assert_array_equal(odds(base) + delta >= 0, csv.Transported)
            continue
        stats = {label: measure(y, base, v, parts[source]) for label, v in d.items()}
        b = expit(odds(base) + d["01"])
        stats["12_over_01"] = measure(y, b, d["12"] - d["01"], parts[source])
        for label in ("01", "05", "11", "16", "12_over_01"):
            v = d[label] if label in d else d["12"] - d["01"]
            stats[label]["by_order"] = paired(
                g, y, base if label in d else b, np.where(np.isfinite(base), v, np.nan)
            )
        valid = np.flatnonzero(np.isfinite(base))
        results[key] = dict(
            correct=int(((base[valid] >= 0.5) == y[valid]).sum()), rows=len(valid), results=stats
        )
        print(key, results[key]["correct"], {k: v["net"] for k, v in stats.items()}, flush=True)
    assert [results["fresh"]["results"][k]["net"] for k in ("01", "05", "06", "11", "16")] == [
        5,
        15,
        20,
        78,
        31,
    ]
    return results


def prepare():
    s = data()
    ids, g, y, _, bases, views = s
    n = len(y)
    x, truth, groups, roster = load_manifest()
    for a, b in [(y, truth), (g, groups), (ids, roster)]:
        np.testing.assert_array_equal(a, b)
    weak, ordinary, regional, folds = fresh()
    routed = routed_predictions(s)
    region = {k: p[:n] for k, p in routed.items()}
    region.update(test=routed["fold"][n:], fresh=regional)
    refs = {k: p[:n] for k, p in bases.items()}
    refs.update(
        test=bases["fold"][n:],
        fresh=weak,
        strong=expit(0.4 * odds(weak) + 0.6 * odds(regional)),
        causal=expit(0.5 * (odds(ordinary) + odds(regional))),
    )
    parts = {k: [views[k + str(i)][0] for i in range(5)] for k in bases}
    parts["fresh"] = folds
    return ids, g, y, x, refs, parts, region


def candidate(ids, g, y, x, refs, report):
    """Keep the paid Earth transfer separate from all scheduled candidates."""
    validation = {k: v["earth"] for k, v in report["by_reference"].items()}
    if not all(v["net"] > 0 and v["log_gain"] > 0 for v in validation.values()):
        return None
    n = len(y)
    cell, _ = profiles(x, g)
    parent = refs["test"]
    source = OUT / "full.npz"
    with np.load(source) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        target = np.where(cell[n:] < 2, z["pred"][1], parent)
    labels = odds(target) + odds(parent) >= 0
    prev = archive(ids[n:])
    dest = ART / "local_d14/shortlist/20_roster_earth.csv"
    for file in dest.parent.glob("*.csv"):
        if int(file.name[:2]) < 20:
            prev[sha256(file)] = pd.read_csv(file).Transported.to_numpy()
    assert not any(np.array_equal(labels, p) for p in prev.values())
    assert int(np.sum(labels != (parent >= 0.5))) == report["inference"]["earth"]["changes"]
    packet = dict(parent=parent, ids=ids[n:], old=parent, new=target, weight=0.5, recipe="increment")
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method="Half of the log odds gap to ranked charge and booking Causilo for positive-charge passengers routed to Earth. Separate contexts by F deck versus other. Subgroup selected on reused labels.",
        details="reports/local_d14/roster_cells.json",
        sources={str(source.relative_to(ART.parent)): sha256(source)},
        validation=validation,
    )
    name = freeze("roster_earth", packet, evidence, batch="d14")
    path = ART / name / "submission.csv"
    np.testing.assert_array_equal(labels, pd.read_csv(path).Transported)
    copyfile(path, dest)
    assert sha256(path) == sha256(dest)
    return dict(name=name, sha256=sha256(path), file=str(dest.relative_to(ART.parent)), scheduled=False)


def run():
    ids, g, y, x, refs, parts, region = prepare()
    diagnostic, refs["rerouted"] = audit()
    result = dict(
        audit=diagnostic,
        references=dict(
            fold="Historical replay with cross-partition calibration exposure.",
            rerouted="Same target, regional input for calibration only. Still excludes 161.",
            fresh="Four-model refit by booking, no historical inputs.",
            strong="40% fresh, 60% regional in log odds on the same outer split.",
            causal="50% global Causilo, 50% regional in log odds on the same outer split.",
            alt="Previous alternative partition, different four-model baseline.",
        ),
        scope="All passenger labels have been used in development. No untouched validation sample. Per-order intervals describe variation on these fitted predictions only.",
    )
    result["planned"] = controls(ids, g, y, x, refs, parts, region)
    result["specialists"] = specialists(ids, g, y, x, refs, parts)
    result["candidate"] = candidate(ids, g, y, x, refs, result["specialists"])
    (REPORT / "roster_cells.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    return result


def matched(key, cell, ids, g, y, base, folds):
    n = len(y)
    rows = np.arange(n, len(ids)) if key == "test" else np.arange(n)
    preds = np.full((3, len(ids)), np.nan)
    peak = 0
    for i, expected in enumerate(folds):
        tag = "full" if key == "test" else key + str(i)
        t, q = split(tag)
        np.testing.assert_array_equal(q, expected)
        assert t.max() < n and not np.intersect1d(g[t], g[q]).size
        for earth in (False, True):
            if earth:
                t, q = t[cell[t] < 2], q[cell[q] < 2]
            with np.load(OUT / ("earth_" * earth + tag + ".npz")) as z:
                for k, a in dict(
                    ids=ids[q], t=t, q=q, labels=y[t], train_cell=cell[t], cell=cell[q], weights=WEIGHT
                ).items():
                    np.testing.assert_array_equal(z[k], a)
                if earth:
                    p = z["pred"]
                    if key == "fresh" or len(p) == 2:
                        np.testing.assert_array_equal(z["seeds"], [SEED, SECOND])
                        np.testing.assert_array_equal(p[1], preds[1, q])
                    else:
                        np.testing.assert_array_equal(z["seeds"], [SEED])
                    preds[2, q] = p[0]
                else:
                    if "seeds" in z:
                        np.testing.assert_array_equal(z["seeds"], [SEED, SEED])
                    assert np.isnan(preds[:2, q]).all()
                    preds[:2, q] = z["pred"]
                peak = max(peak, float(z["peak_mib"]))
    pred = preds[:, rows]
    for i in range(3):
        valid = np.isfinite(base) & ((cell[rows] < 2) if i >= 2 else True)
        np.testing.assert_array_equal(np.isfinite(pred[i]), valid)
        assert np.all((pred[i, valid] > 0) & (pred[i, valid] < 1))
    return pred, round(peak)


def changes(eta, scores, cell):
    raw, rank, short = odds(scores)
    dr, dv = raw - eta, rank - eta
    paid = cell < 2
    out = dict(
        raw=0.5 * dr,
        rank=0.5 * dv,
        pool=0.25 * (dr + dv),
        contrast=0.5 * (rank - raw),
        agree=0.5 * np.where(dr * dv > 0, np.sign(dr) * np.minimum(abs(dr), abs(dv)), 0.0),
    )
    out.update(
        earth=np.where(paid, 0.5 * dv, 0.0),
        earth_short=np.where(paid, 0.5 * (short - eta), 0.0),
        earth_mean=np.where(paid, 0.25 * (rank + short - 2 * eta), 0.0),
        earth_agree=np.where(
            paid & (dv * (short - eta) > 0), 0.5 * np.sign(dv) * np.minimum(abs(dv), abs(short - eta)), 0.0
        ),
    )
    return out


def transfer(cell, ids, g, y, eta, delta):
    n = len(y)
    full = (eta + delta >= 0) != (eta >= 0)
    assert not full[cell[n:] >= 2].any()
    reduced = []
    for tag in REDUCED:
        t, q = indices(tag, True, cell)
        assert t.max() < n <= q.min() and not np.intersect1d(g[t], g[q]).size
        with np.load(OUT / ("earth_" + tag + ".npz")) as z:
            for k, a in dict(
                ids=ids[q],
                q=q,
                t=t,
                labels=y[t],
                train_cell=cell[t],
                cell=cell[q],
                seeds=[SEED],
                weights=WEIGHT,
            ).items():
                np.testing.assert_array_equal(z[k], a)
            pred = z["pred"][0]
        target = q - n
        v = np.zeros(len(eta))
        v[target] = 0.5 * (odds(pred) - eta[target])
        reduced.append((eta + v >= 0) != (eta >= 0))
    count = np.sum(reduced, axis=0)
    return dict(
        target=int(full.sum()),
        per_trial=np.sum(reduced, axis=1).tolist(),
        retained=np.bincount(count[full], minlength=5).tolist(),
        additional=np.bincount(count[~full & (cell[n:] < 2)], minlength=5).tolist(),
    )


def previous_changes(ids, g, y, x, refs):
    # 17-19 combine disjoint changes already covered by 01-16.
    n = len(y)
    pay = paying(x)
    use = eligible(x)
    multi = use & (np.bincount(g)[g] > 1)
    up = masks(ids)[0]
    first = shortlist(data())
    touched = {}
    for key in ("fold", "alt", "test"):
        eta = odds(refs[key])
        extra = np.zeros((2, len(eta)))
        for tag in ["full"] if key == "test" else [f"{key}{k}" for k in range(5)]:
            offset = n if key == "test" else 0
            a, p = earth_views(tag, SEED, 1, ids, g, y, pay)
            b, r = earth_views(tag, SECOND, 1, ids, g, y, pay)
            np.testing.assert_array_equal(a, b)
            gap = (p[:4] + r[:4]).mean(0) / 2 - eta[a - offset]
            extra[0, a - offset] = 0.75 * up[a] * np.maximum(gap, 0)
            a, p = read((ids, g, y, use), tag)
            keep = multi[a] & np.isin(a, split(tag)[1])
            extra[1, a[keep] - offset] = odds(p[0, keep]) - eta[a[keep] - offset]
        assert not np.any(np.nan_to_num(extra[0] * extra[1]))
        labels = eta + extra >= 0
        if key == "test":
            for k, new in enumerate(labels, start=15):
                (path,) = (ART / "local_d14/shortlist").glob(f"{k}_*.csv")
                np.testing.assert_array_equal(pd.read_csv(path).Transported, new)
        else:
            touched[key] = np.isfinite(eta) & np.any(np.vstack([first[key], labels]) != (eta >= 0), axis=0)
    return touched


def specialists(ids, g, y, x, refs, parts):
    cell, table = profiles(x, g)
    n = len(y)
    report = dict(
        analysis="Matched raw/ranked predictions. Transfer half the log-odds gap. Pool averages the two. Contrast takes half of ranked minus raw. Agree uses the smaller gap if signs match. The Earth payer restriction, reduced fields and seed replication were selected after seeing the first four-fold results.",
        features=[len(x.columns), len(table.columns), len(table.loc[:, :"personal_share"].columns)],
        seeds=[SEED, SECOND],
        seed_check="Identical ranked probabilities on all four fresh folds for both single-member seeds. No separate evidence. Earth_mean averages ranked and reduced fields. Earth_agree takes the smaller of both corrections when signs match. Both combinations examined post hoc.",
        cells=["Earth pay F", "Earth pay other", "Mars pay", "Europa pay", "Earth zero", "other zero"],
        train=np.bincount(cell[:n]).tolist(),
        test=np.bincount(cell[n:]).tolist(),
        by_reference={},
    )
    common = np.isfinite(refs["fold"]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ["fold", "alt", "fresh"]]
    )
    report["common_errors"] = int(common.sum())
    earlier = previous_changes(ids, g, y, x, refs)
    uncorrected = common & ~earlier["fold"]
    report["common_not_fixed_by_first19_on_fold"] = int(uncorrected.sum())
    peaks = []
    fixed = {}
    for key in ("fresh", "fold", "alt", "test"):
        panels = dict(
            fresh=["strong", "causal", "fresh"], fold=["fold", "rerouted"], alt=["alt"], test=["test"]
        )[key]
        folds = parts[key] if key != "test" else [np.arange(n, len(ids))]
        pred, peak = matched(key, cell, ids, g, y, refs[key], folds)
        peaks.append(peak)
        if key != "test":
            r = np.flatnonzero(np.isfinite(refs[key]))
            report[key + "_direct"] = dict(
                raw=int(((pred[0, r] >= 0.5) == y[r]).sum()),
                ranked=int(((pred[1, r] >= 0.5) == y[r]).sum()),
                replacement=measure(y, pred[0], odds(pred[1]) - odds(pred[0]), folds),
            )
        for panel in panels:
            base = refs[panel]
            eta = odds(base)
            shifts = changes(eta, pred, cell[n:] if key == "test" else cell[:n])
            if key == "test":
                before = base >= 0.5
                old = []
                for i in range(1, 20):
                    (path,) = (ART / "local_d14/shortlist").glob(f"{i:02d}_*.csv")
                    csv = pd.read_csv(path)
                    np.testing.assert_array_equal(csv.PassengerId, ids[n:])
                    old.append(csv.Transported.to_numpy() != before)
                touched = np.any(old, axis=0)
                assert touched.sum() == 122
                stats = {}
                for name, v in shifts.items():
                    assert np.isfinite(v).all()
                    flip = (eta + v >= 0) != before
                    stats[name] = dict(
                        changes=int(flip.sum()),
                        new=int((flip & ~touched).sum()),
                        by_cell=np.bincount(cell[n:][flip], minlength=6).tolist(),
                    )
                report["inference"] = stats
                report["earth_drop_quarter"] = transfer(cell, ids, g, y, eta, shifts["earth"])
                print("test", [(k, v["changes"], v["new"]) for k, v in stats.items()])
                continue
            stats = {}
            before = base >= 0.5
            for name, v in shifts.items():
                row = measure(y, base, v, folds)
                correct = ((eta + v) >= 0) == y
                gain = correct.astype(int) - ((before == y).astype(int))
                row["cell_net"] = np.bincount(cell[r], weights=gain[r], minlength=6).astype(int).tolist()
                assert sum(row["cell_net"]) == row["net"]
                row["common_fixed"] = int((common & correct).sum())
                row["missed_by_first19_on_fold"] = int((uncorrected & correct).sum())
                if panel in earlier:
                    row["outside_previous_changes"] = compare(y, base, v, r[~earlier[panel][r]])
                if name in ("rank", "earth", "earth_short", "earth_mean", "earth_agree"):
                    row["by_order"] = paired(g, y, base, np.where(np.isfinite(base), v, np.nan))
                if panel in ("fold", "alt", "strong"):
                    fixed.setdefault(name, []).append(common & correct)
                stats[name] = row
            report["by_reference"][panel] = stats
            print(panel, {k: (v["net"], v["log_gain"]) for k, v in stats.items()}, flush=True)
    report["common_fixed_fold_alt_strong"] = {
        k: int(np.logical_and.reduce(v).sum()) for k, v in fixed.items()
    }
    report["new_common_fixed_fold_alt_strong"] = {
        k: int((uncorrected & np.logical_and.reduce(v)).sum()) for k, v in fixed.items()
    }
    report["largest_single_worker_mib"] = max(peaks)
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
