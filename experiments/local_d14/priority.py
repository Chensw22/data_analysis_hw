"""Reconstruct candidate rules on comparable booking splits before using the ten-attempt budget."""

import json
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.local_d14.roster_contrasts import (
    load,
    budgets,
    signals,
    combine,
    single,
    receipt_features,
    CACHE,
    REPORT,
    ART,
    ROOT,
    SCORES,
    archive,
    compare,
    sha256,
)
from experiments.local_d14.second_fares import distance, levels, LEVELS
from experiments.local_d14.payer_pair import direction, pairs
from experiments.local_d14.neighborhoods import charges, solo_fields, fit
from experiments.roster_cells_d14.evaluate import prepare, schedule_inputs, schedule, audit, profiles, odds
from experiments.roster_cells_d14.stability import collect, adjustments, trial
from online_iteration_d11 import replay, freeze

SOURCES = dict(
    fold="fold",
    rerouted="fold",
    alt="alt",
    fresh="fresh",
    strong="fresh",
    causal="fresh",
    aligned="fresh",
    test="test",
)
NAMES = ("balanced", "compact")
REPORT_FILE = REPORT / "priority.json"


def components(x, y, g, ids, cell):
    n = len(y)
    _, labels, groups, roster, refs, _, blocks = load()
    for a, b in [(ids, roster), (g, groups), (y, labels)]:
        np.testing.assert_array_equal(a, b)
    total, count, home, paid = budgets(x, g, cell)
    high, one = receipt_features(x, g, cell)
    source = signals([high, one], blocks, n, 8)
    rare = combine(single(source, 0), single(source, 1), np.maximum)
    gap = distance(total + 0.5 * count, levels())
    mask = paid & (((home == 0) & (gap <= 1)) | ((home == 1) & (gap > 30) & ~high))
    fare = signals(mask, blocks, n, 8)
    pair = signals(direction(total, *pairs(g, cell < 2, total)), blocks, n, 16)
    receipt = combine(rare, combine(pair, fare, np.add), np.add)
    with np.load(ART / "proposal_d14_receipt_mix/prediction_packet.npz") as packet:
        np.testing.assert_array_equal(ids[n:], packet["ids"])
        np.testing.assert_allclose(
            expit(odds(refs["legacy"][n:]) + receipt[1]), replay(packet), rtol=0, atol=1e-12
        )
    fields = solo_fields(x, cell)[0]
    charge = charges(x, g, cell)[0]
    area = fit(x, g, cell, n, blocks, fields, charge)[0]
    # Check that the added terms reconstruct the complete local model without the surname rule.
    with np.load(CACHE / "neighborhoods.npz") as final, np.load(CACHE / "roster_contrasts.npz") as prior:
        np.testing.assert_array_equal(final["ids"], ids)
        expected = odds(refs["aligned"][n:]) + receipt[1] + area["joint"][1] + prior["last"]
        np.testing.assert_allclose(expit(expected), final["aligned"][n:], rtol=0, atol=1e-12)
    return receipt, area["charges"], area["solo"]


def variants(d, up, gap, parts, scale=1.0):
    receipt, bills, solo = parts
    all_bills = d["01"] + scale * (receipt + bills)
    paid = all_bills + 0.75 * up * np.maximum(gap - all_bills, 0)
    common = paid + scale * solo
    broad = common + d["16"]
    tight = common + 0.75 * d["05"] + 0.25 * d["16"]
    return dict(
        balanced=broad + 0.5 * d["20"],
        compact=tight,
        without_party=common,
        without_specialist=broad,
        full_specialist=broad + d["20"],
        compact_without_solo=tight - scale * solo,
        balanced_without_solo=broad + 0.5 * d["20"] - scale * solo,
        receipts_only=receipt,
        **d,
    )


def check_proposals(ids, base, d):
    for label, delta in d.items():
        (file,) = (ART / "local_d14/shortlist").glob(label + "_*.csv")
        csv = pd.read_csv(file)
        np.testing.assert_array_equal(csv.PassengerId, ids)
        np.testing.assert_array_equal(odds(base) + delta >= 0, csv.Transported)


def freeze_final(ids, base, predictions, metrics):
    prior = archive(ids)
    prepared = {}
    for k in NAMES:
        delta = predictions[k]
        trial_rows = {tag: scores[k] for tag, scores in metrics.items()}
        assert all(r["net"] > 0 and r["log_gain"] > 0 for r in trial_rows.values())
        labels = odds(base) + delta >= 0
        assert not any(np.array_equal(labels, v) for v in prior.values())
        assert not any(
            np.array_equal(labels, pd.read_csv(f).Transported)
            for f in ART.glob("proposal_d14_*/submission.csv")
            if f.parent.name != "proposal_d14_" + k
        )
        packet = dict(
            ids=ids, parent=base, old=np.full(len(ids), 0.5), new=expit(delta), weight=1.0, recipe="increment"
        )
        inputs = [SCORES, LEVELS, ART / "local_d14/reference.npz", CACHE / "neighborhoods.npz"]
        evidence = dict(
            reference="59789584",
            exploratory=True,
            method="Use 01, three receipt corrections and cross-deck charges. Apply 75% of remaining positive E/G gap and the solo G neighborhood correction. "
            + ("Add 16 and half of 20." if k == "balanced" else "Add 75% of 05 and 25% of 16."),
            sources={str(p.relative_to(ROOT)): sha256(p) for p in inputs},
            validation={
                s: {j: r[j] for j in ("fixed", "harmed", "net", "log_gain", "fold_net")}
                for s, r in trial_rows.items()
            },
            details=str(REPORT_FILE.relative_to(ROOT)),
        )
        name = freeze(k, packet, evidence, batch="d14")
        csv = ART / name / "submission.csv"
        np.testing.assert_array_equal(pd.read_csv(csv).Transported, labels)
        prepared[k] = dict(
            proposal=name,
            sha256=sha256(csv),
            changed=int(sum(labels != (base >= 0.5))),
            nearest_previous=int(min(np.sum(labels != v) for v in prior.values())),
        )
    return prepared


def run():
    ids, g, y, x, bases, splits, region = prepare()
    n = len(y)
    cell = profiles(x, g)[0]
    features = components(x, y, g, ids, cell)
    inputs = schedule_inputs(ids, g, y, x, bases, splits, ("fold", "alt", "fresh", "test"))
    bases["rerouted"] = audit()[1]
    with np.load(CACHE / "payer_age.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        bases["aligned"] = z["aligned"][:n]
    models = {s: collect(s, ids, g, y, cell, bases[s], splits) for s in inputs}
    report = dict(
        reference="59789584",
        method="01 plus rare receipts, paired Earth bills, second-class price distances and cross-deck charges. Take 75 percent of the remaining positive E/G logit gap. Add the solo G neighborhood. Balanced adds the full party-16 correction and half of specialist-20, i.e. one quarter of its logit gap. Compact uses three quarters of 05 plus one quarter of 16.",
        limits="All are development sensitivities on the same labels. Historical and calibration-rerouted cover 8,532. Alternate covers all 8,693 on five folds. Four other references share four held booking folds of 8,693. The last one is payer_age before any of the receipt terms. Gains are not estimates of hidden test scores. Models and weights were screened on these outcomes.",
        validation={},
        additional_changes={},
        scales={},
        test={},
    )
    for key, src in SOURCES.items():
        base = bases[key]
        d = schedule(base, region[src], *inputs[src])
        d["20"] = adjustments(base, models[src])["20"]
        if key == "test":
            check_proposals(ids[n:], base, d)
            components_now = [v[1] for v in features]
        else:
            tag = dict(fresh="aligned", alt="alternate", fold="legacy")[src]
            components_now = [v[0][tag] for v in features]
        gap = odds(region[src]) - odds(base)

        def build(scale):
            return variants(d, inputs[src][1], gap, components_now, scale)

        options = build(1)
        flipped = {j: (odds(base) + v >= 0) != (base >= 0.5) for j, v in options.items()}
        outside = ~(flipped["balanced"] | flipped["compact"])
        if key == "test":
            report["test"] = freeze_final(ids[n:], base, options, report["validation"])
            report["test"]["shared"] = int(np.sum(flipped["balanced"] & flipped["compact"]))
            report["test"]["outside"] = {k: int(np.sum(outside & f)) for k, f in flipped.items()}
            report["scales"][key] = {
                str(a): {
                    k: int(np.sum((odds(base) + build(a)[k] >= 0) != (odds(base) + options[k] >= 0)))
                    for k in NAMES
                }
                for a in (0.75, 1.25)
            }
            continue
        known = np.flatnonzero(np.isfinite(base))
        report["validation"][key] = {}
        for name, v in options.items():
            if name in NAMES:
                row = trial(g, y, base, v, splits[src])
            else:
                row = compare(y, base, v, known)
            report["validation"][key][name] = row
        report["additional_changes"][key] = {
            j: compare(y, base, v, known[outside[known]])["net"] for j, v in options.items()
        }
        report["scales"][key] = {
            str(a): {k: compare(y, base, build(a)[k], known)["net"] for k in NAMES} for a in (0.75, 1.25)
        }
        print(
            key, [(k, report["validation"][key][k]["net"]) for k in NAMES], report["scales"][key], flush=True
        )
    REPORT_FILE.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["test"])


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
