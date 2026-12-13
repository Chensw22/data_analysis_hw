"""Measure concentration by order and test stability under re-fitting of the readouts."""

from shutil import copyfile
import json
import numpy as np
from threadpoolctl import threadpool_limits
from scipy.special import expit

from experiments.zone_d14.run import data, graph, get_rows, score, odds, OUT
from experiments.zone_d14.random_effect import integrated
from experiments.local_d14.evaluate import compare, SEEDS, ART, REPORT
from kaggle_workflow import sha256
from experiments.local_d14.shortlist import archive
from online_iteration_d11 import freeze
import pandas as pd


def paired(g, y, base, delta):
    valid = np.flatnonzero(np.isfinite(delta))
    _, codes = np.unique(g[valid], return_inverse=True)
    before = (base[valid] >= 0.5) == y[valid]
    after = (odds(base[valid]) + delta[valid] >= 0) == y[valid]
    gain = np.bincount(codes, weights=after.astype(int) - before)
    values, counts = np.unique(gain, return_counts=True)
    samples = np.random.default_rng(20261214).multinomial(len(gain), counts / len(gain), 10000) @ values
    return dict(
        orders_up=int((gain > 0).sum()),
        orders_down=int((gain < 0).sum()),
        net_without_best=int(gain.sum() - gain.max()),
        interval=np.quantile(samples, [0.025, 0.975]).tolist(),
    )


def release(s, report):
    ids, g, y, held, bases, views = s
    n = len(y)
    parent = bases["fold"][n:]
    previous = archive(ids[n:])
    for file in (ART / "local_d14/shortlist").glob("0[1-4]_*.csv"):
        previous[sha256(file)] = pd.read_csv(file).Transported.to_numpy()
    replication = json.loads((REPORT / "replication.json").read_text())["results"]

    def read(path):
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            return dict(fold=np.r_[z["fold"], z["delta"]], alt=np.r_[z["alt"], np.full(4277, np.nan)])

    field = OUT / "joint_party.npz"
    bill_sources = [ART / f"bills_d14/{part}.npz" for part in ("retail_both", "censor_pay")]
    zone = read(field)
    bills = [read(p) for p in bill_sources]
    report["candidates"] = []
    for number, name in [(5, "zone"), (6, "bills_zone")]:
        combined = name == "bills_zone"
        change = {}
        for prefix, values in zone.items():
            extra = sum(b[prefix] for b in bills)
            valid = np.isfinite(values)
            assert np.all(extra[valid] * values[valid] == 0.0)
            change[prefix] = values + extra if combined else values
        stats, labels = score(s, change)
        assert all(stats[p][0] > stats[p][1] and stats[p][2] > 0 for p in bases)
        assert not any(np.array_equal(labels, a) for a in previous.values())
        paths = [field] + (bill_sources if combined else [])
        validation = dict(
            historical=stats, partition_20261214=replication["bills_joint" if combined else "joint"]
        )
        assert validation["partition_20261214"]["net"] > 0
        evidence = dict(
            reference="59789584",
            exploratory=True,
            validation=validation,
            method="G deck, Earth, multi-passenger orders without observed spending by target. Fit a Gaussian Markov field and integrate booking random effects. Transfer 75% of the logit gap."
            + (" Add the disjoint D14 bills adjustment for paying passengers." if combined else ""),
            sources={str(p.relative_to(ART.parent)): sha256(p) for p in paths},
            details="reports/local_d14/zone.json",
        )
        packet = dict(
            parent=parent,
            ids=ids[n:],
            old=np.full(4277, 0.5),
            new=expit(change["fold"][n:]),
            weight=1.0,
            recipe="increment",
        )
        proposal = freeze(name, packet, evidence, batch="d14")
        csv = ART / proposal / "submission.csv"
        restored = pd.read_csv(csv)
        np.testing.assert_array_equal(restored.PassengerId, ids[n:])
        np.testing.assert_array_equal(restored.Transported, labels)
        np.testing.assert_array_equal(labels, parent * np.exp(change["fold"][n:]) >= 1 - parent)
        previous[sha256(csv)] = labels
        ready = ART / f"local_d14/shortlist/{number:02d}_{name}.csv"
        copyfile(csv, ready)
        assert sha256(ready) == sha256(csv)
        report["candidates"].append(
            dict(
                proposal=proposal,
                sha256=sha256(csv),
                file=str(ready.relative_to(ART.parent)),
                validation=validation,
            )
        )


def run():
    s = data()
    ids, g, y, held, bases, views = s
    n = len(y)
    models, eligible, gates = graph(ids, g, 0.5)
    (x, prior), pop = models["shared_field"]
    t, q = get_rows("full")
    b = q[gates["party"][q]]
    high = integrated(x, prior, g, t[pop[t]], b, y, eligible, False, order=64)
    logit = odds(bases["fold"][n:])
    report = dict(
        reference="59789584",
        note="The interval resamples whole bookings 10000 times, conditional on fixed predictions and prior screening. Reassign re-fits both baseline heads on four other partitions of calibration bookings. No new labels.",
        methods={},
    )
    with np.load(OUT / "joint_party.npz") as fitted:
        p32 = expit(logit[b - n] + fitted["delta"][b - n])
        p64 = expit(0.25 * logit[b - n] + 0.75 * high)
        report["quadrature"] = dict(
            rows=len(b),
            max_probability_change=float(np.max(abs(p32 - p64))),
            changed=int(np.sum((p32 >= 0.5) != (p64 >= 0.5))),
        )
    edits = {}
    for name, ratio in (
        ("shared_field_party_75", 0.75),
        ("long_field_party_100", 1.0),
        ("joint_party", 0.75),
    ):
        path = OUT / (name + ".npz")
        with np.load(path) as z:
            np.testing.assert_array_equal(z["ids"], ids[n:])
            shifts = dict(fold=np.r_[z["fold"], z["delta"]], alt=np.r_[z["alt"], np.full(4277, np.nan)])
        r, forecast = score(s, shifts)
        edits[name] = forecast != (logit >= 0)
        r["sha256"] = sha256(path)
        for prefix, base in bases.items():
            delta = shifts[prefix][:n]
            np.testing.assert_array_equal(np.isfinite(delta), np.isfinite(base[:n]))
            assert not np.any(delta[np.isfinite(delta) & ~gates["party"][:n]])
            r[prefix + "_paired"] = paired(g, y, base, delta)
            reread = []
            for seed in SEEDS:
                with np.load(ART / f"local_d14/cal_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[:n])
                    offset = z["ref_" + prefix]
                revised = expit(odds(base[:n]) + offset)
                change = delta - ratio * offset * gates["party"][:n]
                reread.append(compare(y, revised, change, np.flatnonzero(np.isfinite(delta)))["net"])
            r[prefix + "_reassign"] = reread
        report["methods"][name] = r
        print(name, r, flush=True)
    report["pairwise_different"] = {
        a: {b: int((edits[a] != edits[b]).sum()) for b in edits if a != b} for a in edits
    }
    report["random_effect"] = json.loads((OUT / "random_effect.json").read_text())
    print(report["quadrature"], report["pairwise_different"])
    release(s, report)
    (REPORT / "zone.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
