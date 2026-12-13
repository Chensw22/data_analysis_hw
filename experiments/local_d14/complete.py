"""Full-denominator local evaluation for the 98% target.

Each contributing forecast excludes the target's entire booking. We average
probabilities or log odds by fixed rules, never train on pooled OOF vectors.
The global and regional folds differ. All partitions have been used for
engineering and model selection, so this is a development score.
"""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits

from experiments.lightpfn_d02.run import DESIGN
from experiments.exposure_d14.context import assessment
from experiments.local_d14.evaluate import ART, REPORT, ROOT, odds, compare, sha256
from experiments.local_d14.overlap import global_predictions, regional_predictions
from experiments.roster_cells_d14.worker import OUT, WEIGHT, profiles, split, load_manifest
from experiments.zone_d14.paid import masks
from experiments.cabin_party_d14.worker import eligible
from experiments.cabin_party_d14.evaluate import read
from experiments.zone_d14.assess import paired

CACHE = ART / "complete_d14"


def data():
    x, y, g, ids = load_manifest()
    n = len(y)
    assert n == 8693 and len(ids) == n + 4277 and len(np.unique(ids)) == len(ids)
    assert not np.intersect1d(g[:n], g[n:]).size
    global_pair = global_predictions(ids, g, y)
    alt, regional = regional_predictions(ids, g, y)
    # Both OOF routing schemes use the full training fit at deployment.
    regional[n:] = alt[n:]
    cell, _ = profiles(x, g)
    use = eligible(x)
    party = use & (np.bincount(g)[g] > 1)
    up = masks(ids)[0]
    assert not np.any(party & (up | (cell < 2)))
    branches = {}
    for key, region, count in (("fresh", regional, 4), ("alt", alt, 5)):
        tags = [f"{key}{i}" for i in range(count)] + ["full"]
        candidate, person, raw, bill = np.full((4, len(ids)), np.nan)
        coverage = np.zeros(len(ids), int)
        if key == "alt":
            bill[:n] = 0.0
        bill[n:] = 0.0
        for path in ("retail_both", "censor_pay"):
            with np.load(ART / f"bills_d14/{path}.npz") as z:
                np.testing.assert_array_equal(z["ids"], ids[n:])
                if key == "alt":
                    bill[:n] += z[key]
                bill[n:] += z["delta"]
        for tag in tags:
            t, q = split(tag)
            assert t.max() < n and not np.intersect1d(g[t], g[q]).size
            if tag != "full":
                np.testing.assert_array_equal(np.sort(np.r_[t, q]), np.arange(n))
            else:
                np.testing.assert_array_equal(t, np.arange(n))
                np.testing.assert_array_equal(q, np.arange(n, len(ids)))
            coverage[q] += 1
            with np.load(OUT / f"{tag}.npz") as z:
                for field, value in dict(
                    t=t, q=q, ids=ids[q], cell=cell[q], labels=y[t], weights=WEIGHT
                ).items():
                    np.testing.assert_array_equal(z[field], value)
                raw[q], candidate[q] = z["pred"]
            r, v = read((ids, g, y, use), tag)
            np.testing.assert_array_equal(r, q[use[q]])
            person[r] = v[0]
            if key == "fresh" and tag != "full":
                with np.load(ART / f"replication_d14/fold{tag[-1]}.npz") as z:
                    for field, value in dict(t=t, q=q, ids=ids[q]).items():
                        np.testing.assert_array_equal(z[field], value)
                    bill[q] = z["bills"]
        assert np.all(coverage == 1)
        np.testing.assert_array_equal(np.isfinite(person), use)
        assert np.isfinite([raw, candidate, region, bill]).all() and np.all(bill[party] == 0)
        branches[key] = dict(region=region, raw=raw, ranked=candidate, person=person, bill=bill)
    for key, v in branches["fresh"].items():
        np.testing.assert_array_equal(v[n:], branches["alt"][key][n:])
    return x, y, g, ids, global_pair, cell, party, up, branches


def assemble(global_pair, cell, party, up, branch):
    region = branch["region"]
    start = (global_pair + region) / 2
    base = odds(start)
    target = odds(branch["ranked"])
    body = base + branch["bill"]
    geo = body + 0.75 * up * np.maximum(0.0, odds(region) - body)

    def local(eta):
        paid = np.where(cell < 2, (target + eta) / 2, eta)
        return expit(np.where(party, odds(branch["person"]), paid))

    return dict(
        base=start,
        broad=expit(0.5 * (base + target)),
        paid=expit(np.where(cell < 2, (target + base) / 2, base)),
        party=np.where(party, branch["person"], start),
        local=local(base),
        bills=local(body),
        sequence=local(geo),
    )


def stats(y, g, ref, p):
    n = len(y)
    q = np.arange(n)
    before = ref[:n]
    assert np.all((p > 0) & (p < 1)) and p.shape == ref.shape
    d = odds(p[:n]) - odds(before)
    row = compare(y, before, d, q)
    correct = int(((p[:n] >= 0.5) == y).sum())
    assert correct == int(((before >= 0.5) == y).sum()) + row["net"]
    row.update(
        correct=correct,
        accuracy=correct / n,
        shortfall=(98 * n + 99) // 100 - correct,
        test_delta=int(((p[n:] >= 0.5) != (ref[n:] >= 0.5)).sum()),
    )
    return row


def conditional(ids, g, y, cell):
    # Use only the actual activity-specific forecasts, never the older
    # pseudo-label anchor whose coverage was limited to 8,532 passengers.
    n = len(y)
    paid = cell < 4
    with np.load(DESIGN / "design.npz") as z:
        for name, value in dict(ids=ids, group=g, y=y).items():
            np.testing.assert_array_equal(z[name], value)
        fold, reserved = z["folds"][0], z["reserved"]
    record = json.loads((ROOT / "reports/rank_first/causilo_spending_context_full.json").read_text())
    for context in record["contexts"]:
        side = paid == context["paid"]
        k = context["fold"]
        train = side[:n] & (fold[:n] != k) & ~reserved[:n]
        query = side & (fold == k)
        assert train.sum() == context["train"] and query.sum() == context["query"]
        assert not np.intersect1d(g[:n][train], g[query]).size
    with np.load(ART / "causilo_spending_context_full.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        oof = z["conditional"][:n]
    with np.load(ART / "proposal_rank_first_spending_context/prediction_packet.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids[n:])
        np.testing.assert_array_equal(z["observed_positive"], paid[n:])
        for info in json.loads(z["training"].item()):
            active = paid == info["observed_positive"]
            assert active[:n].sum() == info["train"] and active[n:].sum() == info["test"]
        return np.r_[oof, z["specialist"]]


def run():
    x, y, g, ids, global_pair, cell, party, up, branches = data()
    n = len(y)
    panels = {k: assemble(global_pair, cell, party, up, v) for k, v in branches.items()}
    geometry, new = assessment(ids, g, y, cell)
    for key, branch in branches.items():
        with_exposure = assemble(global_pair, cell, party, up, dict(branch, ranked=new[key]))
        for name in ("broad", "paid", "sequence"):
            panels[key]["exposure_" + name] = with_exposure[name]
    a, b = panels.values()
    for k, p in a.items():
        np.testing.assert_array_equal(p[n:], b[k][n:])
    panels["mean"] = {k: (p + b[k]) / 2 for k, p in a.items()}
    baseline = a["base"]
    rank = (branches["fresh"]["ranked"] + branches["alt"]["ranked"]) / 2
    matched = conditional(ids, g, y, cell)
    panels["control"] = dict(
        by_activity=matched,
        paid_pool=np.where(cell < 2, 0.5 * (baseline + rank), baseline),
        paid_alt=np.where(cell < 2, 0.5 * (baseline + branches["alt"]["ranked"]), baseline),
        three_way=(2 * baseline + rank) / 3,
        four_way=(2 * baseline + rank + matched) / 4,
        global_activity=(global_pair + matched) / 2,
    )
    assert ((baseline[:n] >= 0.5) == y).sum() == 7242
    target = (98 * n + 99) // 100
    report = dict(
        train=n,
        bookings=len(np.unique(g[:n])),
        test=len(ids) - n,
        target_correct=target,
        allowed_errors=n - target,
        method="Each row in each constituent is predicted out of booking. Global averages two Causilo seeds. Base averages global and regional probabilities. Broad takes half the log odds gap to the ranked classifier for every passenger. Paid uses it only for the two Earth payer groups. Party replaces unbilled Earth G party probabilities by the individual model. Local uses both. Bills and sequence first add 01 or 12, respectively, then apply local. Mean averages the complete four- and five-fold branches. All test rows use full training fits.",
        caveat="All labels previously used for development. Global and regional partitions differ. No supervised fitting on mixed predictions. No historical calibration or omitted passengers. These are not independent samples.",
        geometry=geometry,
        controls="By_activity is separate Causilo contexts by whether any charges are positive. Paid_pool and paid_alt keep the base regional predictions fixed while averaging in both ranked fits or the alternate fit on Earth payers only. Three_way averages global, the four-fold regional model and the mean of the two ranked specialists. Four_way also includes by_activity. Global_activity averages global and by_activity. Exposed variants add a single fold-specific location feature to the ranked model.",
        results={},
    )
    for prefix, values in panels.items():
        rec = {}
        for name, p in values.items():
            row = stats(y, g, baseline, p)
            row["orders"] = paired(g, y, baseline[:n], odds(p[:n]) - odds(baseline[:n]))
            rec[name] = row
        report["results"][prefix] = rec
        print(prefix, {k: (v["correct"], v["log_gain"]) for k, v in rec.items()})
    # Diagnostic only. Agreement among these models is not a bound on the
    # accuracy of a different future model.
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        omitted = ~z["known"]
    assert omitted.sum() == 161
    for key, values in panels.items():
        for name, p in values.items():
            row = report["results"][key][name]
            row["correct_among_161"] = int(((p[:n][omitted] >= 0.5) == y[omitted]).sum())
    models = [global_pair, *new.values()]
    for branch in branches.values():
        models.extend(branch[k] for k in ("raw", "ranked", "region"))
    models.extend(p for values in panels.values() for p in values.values())
    everyone_wrong = np.logical_and.reduce([(p[:n] >= 0.5) != y for p in models])
    report["model_dependence"] = dict(
        compared_forecasts=len(models),
        description="All listed local combinations plus global, both regional models, both raw/ranked models and both additional exposure views. Counts are diagnostic, never used to choose a passenger prediction.",
        common_wrong=int(everyone_wrong.sum()),
        common_wrong_by_cell=np.bincount(cell[:n][everyone_wrong], minlength=6).tolist(),
        min_common_to_recover=max(0, int(everyone_wrong.sum()) - (n - target)),
    )
    print(report["model_dependence"])
    pooled = {key + "_" + name: p for key, values in panels.items() for name, p in values.items()}
    key = max(pooled, key=lambda k: np.sum((pooled[k][:n] >= 0.5) == y))
    chosen = pooled[key]
    correct = (chosen[:n] >= 0.5) == y
    held = pd.read_csv(ROOT / "data/official/test.csv", usecols=["PassengerId"])
    np.testing.assert_array_equal(held.PassengerId, ids[n:])
    official = pd.read_csv(ART / "proposal_d13_neighborhood/submission.csv")
    np.testing.assert_array_equal(official.PassengerId, ids[n:])
    report["best"] = dict(
        selected_after_screening=key,
        correct=int(correct.sum()),
        accuracy=float(correct.mean()),
        shortfall=int(target - correct.sum()),
        errors=int((~correct).sum()),
        test_diff_from_59789584=int(((chosen[n:] >= 0.5) != official.Transported.to_numpy()).sum()),
        groups=[
            "Earth F paid",
            "Earth other paid",
            "Mars paid",
            "Europa paid",
            "Earth unbilled",
            "other unbilled",
        ],
        counts=np.bincount(cell[:n]).tolist(),
        errors_by_group=np.bincount(cell[:n][~correct], minlength=6).tolist(),
    )
    with np.load(DESIGN / "design.npz") as z:
        folds = z["folds"][0, :n]
    report["best"]["by_global_fold_net"] = [
        compare(y, baseline, odds(chosen) - odds(baseline), np.flatnonzero(folds == i))["net"]
        for i in range(5)
    ]
    report["best"]["among_omitted_161"] = int(correct[omitted].sum())
    report["best"]["other_8532"] = int(correct[~omitted].sum())
    confidence = np.maximum(chosen[:n], 1 - chosen[:n])
    cut = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    sizes = np.bincount(g)[g[:n]]
    buckets = {
        "all": np.ones(n, bool),
        "earth_zero": cell[:n] == 4,
        "earth_zero_solo": (cell[:n] == 4) & (sizes == 1),
        "earth_zero_G": (cell[:n] == 4) & x.Deck.eq("G").to_numpy(bool, na_value=False)[:n],
        "earth_paid": cell[:n] < 2,
        "other": np.isin(cell[:n], [2, 3, 5]),
    }
    report["confidence"] = dict(
        edges=cut,
        common_error_orders=len(np.unique(g[:n][everyone_wrong])),
        by_group={
            name: {
                kind: np.histogram(confidence[subset], cut)[0].tolist()
                for kind, subset in {
                    "rows": mask,
                    "errors": mask & ~correct,
                    "common": mask & everyone_wrong,
                }.items()
            }
            for name, mask in buckets.items()
        },
    )
    with np.load(ART / "local_d14/reference.npz") as z:
        historical = z["primary"]
        np.testing.assert_array_equal(z["ids"], ids)
        np.testing.assert_array_equal(np.isfinite(historical[:n]), ~omitted)
        np.testing.assert_array_equal(historical[n:] >= 0.5, official.Transported)
    report["legacy_sensitivity"] = compare(
        y, historical, odds(chosen) - odds(historical), np.flatnonzero(~omitted)
    )
    print(report["best"])
    CACHE.mkdir(exist_ok=True)
    np.savez_compressed(
        CACHE / "predictions.npz",
        ids=ids,
        group=g,
        y=y,
        cell=cell,
        common_wrong=everyone_wrong,
        **pooled,
    )
    with np.load(CACHE / "predictions.npz") as z:
        np.testing.assert_array_equal(z[key], chosen)
        np.testing.assert_array_equal(z["ids"], ids)
        held["Transported"] = z[key][n:] >= 0.5
    held.to_csv(CACHE / "local_best.csv", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(CACHE / "local_best.csv"), held)
    report["best"]["test_csv_sha256"] = sha256(CACHE / "local_best.csv")
    report["best"]["test_rows"] = len(held)
    (REPORT / "complete.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    return report


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
