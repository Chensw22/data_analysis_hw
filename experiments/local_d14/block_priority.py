"""Refit the two scheduled corrections on contiguous booking blocks, without exporting candidates."""

import argparse
import json
import sys
import resource
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14.booking3 import (
    BLOCK_DIR,
    BLOCK_SEED,
    WIDTH,
    SOURCE,
    WEIGHT,
    load_manifest,
    sha256,
    partition,
    split,
    profiles,
)
from experiments.cabin_party_d14.worker import eligible, design, forecast, SEED, FEES


def party(directory=BLOCK_DIR, splits=None):
    import torch

    torch.set_num_threads(3)
    sys.path.insert(0, str(SOURCE / "packages"))
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    x, y, g, ids = load_manifest()
    use = eligible(x)
    _, single = design(x, g, use)
    if splits is None:
        splits = [split(g, len(y), k, True) for k in range(4)]
    for k, (t, q) in enumerate(splits):
        t, q = t[use[t]], q[use[q]]
        p = forecast(single.iloc[t], y[t], single.iloc[q], SEED)[:, 1]
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        np.savez_compressed(
            directory / f"party_{k}.npz",
            t=t,
            q=q,
            ids=ids[q],
            labels=y[t],
            p=p,
            peak=peak,
            seed=SEED,
            weights=WEIGHT,
        )
        print(k, len(t), len(q), peak, "MiB", flush=True)


def refit(x, y, g, ids, directory=BLOCK_DIR, splits=None):
    from experiments.bills_d14.run import table, combine, study
    from experiments.zone_d14.run import graph
    from experiments.zone_d14.paid import masks
    from experiments.zone_d14.random_effect import integrated

    n = len(y)
    use = eligible(x)
    multi = np.bincount(g)[g] > 1
    models, allowed, gates = graph(ids, g, 0.5)
    (fields, prior), population = models["shared_field"]
    pay = x[FEES].gt(0).any(axis=1).to_numpy()
    billing = dict(earth=x.HomePlanet.eq("Earth").fillna(False).to_numpy(bool), pay=pay, zero=~pay)
    inputs = table(ids)
    bills, zone, personal = np.full((3, n), np.nan)
    peak = 0
    if splits is None:
        splits = [split(g, n, k, True) for k in range(4)]
    for k, (t, q) in enumerate(splits):
        a, b = t[use[t]], q[use[q]]
        with np.load(directory / f"party_{k}.npz") as z:
            for key, v in dict(t=a, q=b, labels=y[a], ids=ids[b], weights=WEIGHT, seed=SEED).items():
                np.testing.assert_array_equal(z[key], v)
            p = z["p"]
            assert np.all((p > 0) & (p < 1))
            personal[b[multi[b]]] = p[multi[b]]
            peak = max(peak, int(z["peak"]))
        i = q[gates["party"][q]]
        zone[i] = integrated(fields, prior, g, t[population[t]], i, y, allowed, False)
        check, arms = study((t, q), inputs, (ids, g, y, billing))
        np.testing.assert_array_equal(check, q)
        arms = combine(arms)
        bills[q] = 0.6 * (arms["censor_pay"] + arms["retail_both"])
    assert np.isfinite(bills).all()
    np.testing.assert_array_equal(np.isfinite(personal), (use & multi)[:n])
    np.testing.assert_array_equal(np.isfinite(zone), gates["party"][:n])
    return (bills, masks(ids)[0][:n], zone, personal), peak


def proposals(base, regional, expert, inputs, d):
    from experiments.local_d14.priority import variants, schedule, odds

    a = schedule(base, regional, *inputs)
    a["20"] = np.where(np.isfinite(expert), 0.5 * (odds(expert) - odds(base)), 0.0)
    parts = d["rare"] + d["payer_pair"] + d["second_fares"], d["charges"], d["solo"]
    return variants(a, inputs[1], odds(regional) - odds(base), parts)


def verify():
    from experiments.local_d14.priority import schedule_inputs, REPORT_FILE, NAMES
    from experiments.local_d14.block_validation import CACHE, shifts
    from experiments.local_d14.roster_contrasts import load, compare

    x, y, g, ids, refs, _, blocks = load()
    n = len(y)
    cell = profiles(x, g)[0]
    inner = [(t, q, y[t] - res) for name, t, q, res, _ in blocks if name == "fresh"]
    folds = [q for _, q, _ in inner]
    base = refs["aligned"][:n]
    inputs = schedule_inputs(ids, g, y, x, dict(fresh=base), dict(fresh=folds), ["fresh"])["fresh"]
    d, _ = shifts(x, y, g, ids, cell, inner)
    with np.load(CACHE / "aligned.npz") as z:
        np.testing.assert_array_equal(ids, z["ids"])
        expert = np.where(cell[:n] < 2, z["ranked"][:n], np.nan)
        options = proposals(base, z["regional"][:n], expert, inputs, d)
    old = json.loads(REPORT_FILE.read_text())["validation"]["aligned"]
    replay = {}
    for name in NAMES:
        row = compare(y, base, options[name], np.arange(n))
        row["fold_net"] = [compare(y, base, options[name], q)["net"] for q in folds]
        assert row == {key: old[name][key] for key in row}, (row, old[name])
        replay[name] = row
    print("four-fold replay", replay, flush=True)
    return replay


def run():
    from scipy.special import expit
    from experiments.local_d14.block_validation import (
        shifts,
        odds,
        predictions,
        summary,
        block_interval,
        REPORT,
    )
    from experiments.local_d14.priority import NAMES, REPORT_FILE

    report = dict(
        method="Apply the previously scheduled balanced and compact rules to three substitute references on identical held-out ranges of 64 booking IDs. Refit bills, group random effects, individual G-deck model, paid specialists and all residuals. Compare the two decisions directly.",
        limits="The leaderboard incumbent cannot be refitted on these partitions. These references share rows, labels and models. The schedule was selected on prior development results. Intervals resample blocks of fitted predictions and do not include selection.",
        seed=BLOCK_SEED,
        width=WIDTH,
        source_sha256=sha256(REPORT_FILE),
        replay=verify(),
        validation={},
    )
    x, y, g, ids = load_manifest()
    n = len(y)
    cell = profiles(x, g)[0]
    fold = partition(g, n, True)
    pair, regional, expert, _ = predictions(x, y, g, ids, cell, blocked=True)
    with np.load(BLOCK_DIR / "comparison.npz") as z:
        for k, v in dict(ids=ids[:n], group=g[:n], y=y, fold=fold, global_pair=pair, region=regional).items():
            np.testing.assert_array_equal(z[k], v)
        inner = [(*split(g, n, k, True), z[f"inner{k}"]) for k in range(4)]
        bases = {key: z[key] for key in ("global_pair", "blend", "payer_age")}
    d, _ = shifts(x, y, g, ids, cell, inner)
    inputs, report["party_peak_mib"] = refit(x, y, g, ids)
    for label, base in bases.items():
        options = proposals(base, regional, expert, inputs, d)
        comparison = {}
        for name in NAMES:
            comparison[name] = base, expit(odds(base) + options[name])
        comparison["balanced_over_compact"] = (
            comparison["compact"][1],
            comparison["balanced"][1],
        )
        report["validation"][label] = {}
        for name, (before, after) in comparison.items():
            row = summary(y, g, fold, before, after)
            row["block_interval"] = block_interval(g, y, before, after)
            report["validation"][label][name] = row
            print(
                label,
                name,
                row["net"],
                row["by_fold"],
                row["log_gain"],
                row["block_interval"],
            )
    (REPORT / "block_priority.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--party",
        action="store_true",
        help="Fit the smaller Causilo model in .venv-tabpfn.",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    with threadpool_limits(3 if args.party else 1):
        if args.party:
            party()
        elif args.verify:
            verify()
        else:
            run()
