"""Separate the E/G upshift from 09 and apply it after the bill model.

All versions are exploratory. Carry the E/G rule forward on each possible
best after the first two trials. Only close the remaining gap after 01.
Include the Earth F diversity signal as an ablation, not a default.
"""

import json
from shutil import copyfile

import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.local_d14.evaluate import ART, REPORT, ROOT, SEEDS, compare, odds, sha256
from experiments.local_d14.shortlist import archive
from experiments.zone_d14.assess import paired
from experiments.zone_d14.paid import OUT, masks, fresh
from experiments.zone_d14.regional import CACHED, routed_predictions
from experiments.zone_d14.run import data, score, graph
from experiments.zone_d14.random_effect import integrated
from online_iteration_d11 import freeze, replay

BILLS = [ART / f"bills_d14/{key}.npz" for key in ("retail_both", "censor_pay")]
DIVERSITY = ART / "concentration_d14/Earth_1_1.5.npz"
ZONE = ART / "zone_d14/joint_party.npz"
PICKS = ("up", "bills_up", "zone_up", "bills_zone_up")


def corrections(p, r, up, bills, diversity, zone):
    gap = odds(r) - odds(p)
    initial = 0.75 * up * np.maximum(0, gap)
    later = 0.75 * up * np.maximum(0, gap - bills)
    assert not np.any(np.nan_to_num(zone) * np.nan_to_num(abs(bills) + abs(initial) + abs(later)))
    return dict(
        up=initial,
        zone_up=initial + zone,
        bills_zone_up=bills + later + zone,
        sum_without_diversity=bills + initial,
        up_diversity=initial + diversity,
        bills_diversity=bills + diversity,
        bills_up=bills + later,
        sequence=bills + later + diversity,
        additive=bills + initial + diversity,
    )


def cross(ids, y, p, r, up, d, key, zone, party):
    n = len(y)
    ok = np.flatnonzero(np.isfinite(p[:n]))
    result = {k: [] for k in (*PICKS, "up_after_bills", "sequence", "diversity_after_bills_up")}
    for a in SEEDS:
        with np.load(ART / f"local_d14/cal_{a}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[:n])
            adjustment = z["ref_" + key]
            ref = expit(odds(p[:n]) + adjustment)
            adjusted_zone = zone[:n] - 0.75 * adjustment * party[:n]
        row = {k: [] for k in result}
        for b in SEEDS:
            with np.load(ART / f"local_d14/bills_{b}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                b1 = z[key].sum(1)
            pred = corrections(ref, r[:n], up[:n], b1, d[:n], adjusted_zone)
            for name in (*PICKS, "sequence"):
                row[name].append(compare(y, ref, pred[name], ok)["net"])
            for name, shift, proposal in [
                ("up_after_bills", b1, "bills_up"),
                ("diversity_after_bills_up", pred["bills_up"], "sequence"),
            ]:
                parent = expit(odds(ref) + shift)
                row[name].append(compare(y, parent, pred[proposal] - shift, ok)["net"])
        for name in row:
            result[name].append(row[name])
    return result


def evaluate():
    s = data()
    ids, g, y, _, refs, _ = s
    n = len(y)
    up = masks(ids)[0]
    routed = routed_predictions(s)
    with np.load(DIVERSITY) as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        d = np.r_[z["fresh"], z["delta"]]
        assert np.isfinite(d).all() and not np.any(d[up])
        for key, p in refs.items():
            ok = np.isfinite(p[:n])
            np.testing.assert_array_equal(z[key][ok], d[:n][ok])
    fields, eligible, gates = graph(ids, g, 0.5)
    party = gates["party"]
    (design, prior), pop = fields["shared_field"]
    assert not np.any(party & up)
    shifts = {}
    stress = {}
    for key, p in refs.items():
        bills = np.zeros(len(ids))
        for path in BILLS:
            with np.load(path) as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                bills += np.r_[z[key], z["delta"]]
        with np.load(ART / "proposal_d14_bills/prediction_packet.npz") as z:
            np.testing.assert_allclose(replay(z), expit(odds(p[n:]) + bills[n:]), atol=1e-12, rtol=0)
        with np.load(ZONE) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            zone = np.r_[z[key], z["delta"]]
        for name, v in corrections(p, routed[key], up, bills, d, zone).items():
            shifts.setdefault(name, {})[key] = v
        stress[key] = cross(ids, y, p, routed[key], up, d, key, zone, party)
    parent, _, regional, folds = fresh()
    bill, zone = np.zeros((2, n))
    for k, q in enumerate(folds):
        with np.load(OUT / f"fold{k}.npz") as z:
            bill[q] = z["bills"]
            t = z["t"]
        b = q[party[q]]
        target = integrated(design, prior, g, t[pop[t]], b, y, eligible, False)
        zone[b] = 0.75 * (target - odds(parent[b]))
    assert compare(y, parent, zone, np.arange(n))["net"] == 15
    refit = corrections(parent, regional, up[:n], bill, d[:n], zone)
    report = dict(
        reference="59789584",
        selection="Post hoc local stress test. After the historical screens for 01, 09 and 33 spending variants, we compared these combinations on the same passengers. Every split has been used for development. The four-fold refit uses a different reference that does not yet contain the regional component.",
        historical={},
        replication={},
        cross=stress,
        seeds=SEEDS,
        calibration="Rows vary the 4 booking assignments of the calibration layer. Columns vary both bill tree seeds. Net gains are over the unmodified reference except for up_after_bills and diversity_after_bills_up, which assess only the last component.",
    )
    concentration = json.loads((DIVERSITY.parent / "summary.json").read_text())
    report["diversity_checks"] = concentration["calibration_check"]
    previous = json.loads((REPORT / "paid.json").read_text())
    for name, shift in shifts.items():
        h, _ = score(s, shift)
        for k, p in refs.items():
            h["orders_" + k] = paired(g, y, p, shift[k][:n])
        report["historical"][name] = h
        v = refit[name]
        r = compare(y, parent, v, np.arange(n))
        r["fold_net"] = [compare(y, parent, v, q)["net"] for q in folds]
        report["replication"][name] = r
        print(name, h["fold"], h["alt"], h["changes"], r["net"], r["fold_net"])
    for field in ("fold", "alt", "fold_net", "alt_net", "changes"):
        assert (
            json.loads(json.dumps(report["historical"]["up"][field])) == previous["historical"]["up"][field]
        )
    for field, value in report["replication"]["up"].items():
        assert previous["replication"]["up"][field] == value
    for key, checks in stress.items():
        print(
            key,
            {k: [int(np.min(v)), int(np.max(v)), int(np.sum(np.array(v) > 0))] for k, v in checks.items()},
        )
    return ids[n:], refs["fold"][n:], {k: shifts[k]["fold"][n:] for k in PICKS}, report


def release():
    ids, parent, shifts, report = evaluate()
    prior = archive(ids)
    shortlist = ART / "local_d14/shortlist"
    earlier = sorted(f for f in shortlist.glob("*.csv") if int(f.name[:2]) <= 10)
    assert len(earlier) == 10
    for file in earlier:
        table = pd.read_csv(file)
        np.testing.assert_array_equal(ids, table.PassengerId)
        prior[sha256(file)] = table.Transported.to_numpy()
    report["candidates"] = []
    for number, key in enumerate(PICKS, 11):
        hist = report["historical"][key]
        check = report["replication"][key]
        assert check["net"] > 0 and check["log_gain"] > 0
        for tag in ("fold", "alt"):
            fix, harm, gain = hist[tag]
            assert fix > harm and gain > 0 and hist["orders_" + tag]["net_without_best"] > 0
            assert np.min(report["cross"][tag][key]) > 0
        pattern = key.removesuffix("_up") if key != "up" else None
        before = parent
        paths = [CACHED / f"full_cluster{i}.npz" for i in range(6)]
        if pattern:
            source = ART / f"proposal_d14_{pattern}/prediction_packet.npz"
            with np.load(source) as z:
                np.testing.assert_array_equal(ids, z["ids"])
                np.testing.assert_array_equal(parent, z["parent"])
                before = replay(z)
            paths.append(source)
        if "bills" in key:
            paths.extend(BILLS)
        if "zone" in key:
            paths.append(ZONE)
        # The only changes relative to the conditional predecessor are upward
        # adjustments on the preselected paid E/G scope.
        step = odds(parent) + shifts[key] - odds(before)
        assert step.min() >= -1e-10
        labels = odds(parent) + shifts[key] >= 0
        assert not any(np.array_equal(labels, v) for v in prior.values())
        assert np.sum(labels != (parent >= 0.5)) == hist["changes"]
        increment = int(np.sum(labels != (before >= 0.5)))
        assert increment > 0
        predecessor = "proposal_d14_" + pattern if pattern else "proposal_d13_neighborhood"
        evidence = dict(
            reference="59789584",
            exploratory=True,
            predecessor=predecessor,
            increment=increment,
            details="reports/local_d14/sequence.json",
            method="Start from predecessor. For E/G with observed positive spending only, take 75% of any remaining positive log-odds gap to regional Causilo. No F adjustment.",
            sources={str(path.relative_to(ROOT)): sha256(path) for path in paths},
            validation=dict(historical=hist, partition_20261214=check),
        )
        packet = dict(
            parent=parent,
            ids=ids,
            old=np.full(len(ids), 0.5),
            new=expit(shifts[key]),
            weight=1.0,
            recipe="increment",
        )
        proposal = freeze(key, packet, evidence, batch="d14")
        csv = ART / proposal / "submission.csv"
        np.testing.assert_array_equal(labels, pd.read_csv(csv).Transported)
        target = shortlist / f"{number:02d}_{key}.csv"
        copyfile(csv, target)
        assert sha256(csv) == sha256(target)
        prior[sha256(csv)] = labels
        report["candidates"].append(
            dict(
                proposal=proposal,
                after=predecessor,
                increment=increment,
                file=str(target.relative_to(ROOT)),
                sha256=sha256(target),
            )
        )
    (REPORT / "sequence.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        release()
