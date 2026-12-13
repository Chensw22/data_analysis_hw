"""Compare individual and booking predictions on passenger-disjoint bookings."""

import json
from shutil import copyfile
from scipy.special import expit
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.cabin_party_d14.worker import (
    ART,
    OUT,
    SEED,
    SUBSAMPLES,
    WEIGHT,
    TAGS,
    eligible,
    indices,
    load_manifest,
    split,
)
from experiments.earth_d14.evaluate import setup
from experiments.local_d14.evaluate import odds, compare, REPORT, ROOT, SEEDS, sha256
from experiments.local_d14.shortlist import archive
from experiments.local_d14.overlap import shortlist
from experiments.zone_d14.run import data
from online_iteration_d11 import freeze
from experiments.zone_d14.assess import paired


def allocate(g, joint, person):
    # The law of a mixed outcome is modeled by independent Bernoulli draws,
    # conditional on neither all positives nor all negatives.
    _, j, size = np.unique(g, return_inverse=True, return_counts=True)
    all_yes = np.ones(len(size))
    all_no = np.ones(len(size))
    np.multiply.at(all_yes, j, person)
    np.multiply.at(all_no, j, 1 - person)
    solo = size[j] == 1
    joint = joint.copy()
    joint[solo, 1] = 0
    joint /= joint.sum(axis=1, keepdims=True)
    mixed = np.divide(person - all_yes[j], 1 - all_yes[j] - all_no[j], out=np.zeros(len(j)), where=~solo)
    assert np.all((mixed >= 0) & (mixed <= 1))
    marginal = joint[:, 2] + joint[:, 1] * mixed
    # Compare with assuming equal individual chances whenever outcomes differ.
    equal = joint[:, 2] + joint[:, 1] * 0.5
    np.testing.assert_allclose(equal[solo], marginal[solo])
    return marginal, equal


def read(s, tag):
    ids, g, y, use, *_ = s
    t, q = indices(tag, g, use, len(y))
    with np.load(OUT / f"{tag}_{SEED}.npz") as z:
        for name, expected in dict(
            ids=ids[q], q=q, labels=y[t], support=t, seed=SEED, weights=WEIGHT
        ).items():
            np.testing.assert_array_equal(z[name], expected)
        joint, person = z["joint"], z["person"]
        assert np.all((person > 0) & (person < 1)) and np.all(joint >= 0)
        np.testing.assert_allclose(joint.sum(1), 1.0, atol=2e-6)
        return q, np.stack([person, *allocate(g[q], joint, person)])


def predict(s):
    ids, g, y, use, refs, _ = s
    n = len(y)
    scores = {k: np.full((3, len(p)), np.nan) for k, p in refs.items() if k != "strong"}
    for tag in TAGS:
        k = tag[:-1] if tag != "full" else "test"
        q, output = read(s, tag)
        _, original = split(tag)
        take = np.isin(q, original)
        target = q[take] if k != "test" else q[take] - n
        assert np.isnan(scores[k][:, target]).all()
        scores[k][:, target] = output[:, take]
    scores["strong"] = scores["fresh"]
    for k, v in scores.items():
        needed = use[n:] if k == "test" else use[:n]
        np.testing.assert_array_equal(np.isfinite(v).all(0), needed & np.isfinite(refs[k]))
    return scores


def changes(base, raw, party):
    person, marginal, equal = odds(raw)
    delta = odds(base)
    return dict(
        person=(person - delta) * 0.5,
        mixed=(marginal - delta) * 0.5,
        equal=(equal - delta) * 0.5,
        consensus=(person + marginal - 2 * delta) * 0.25,
        order_effect=(marginal - person) * 0.5,
        party_person=party * (person - delta),
        party_mixed=party * (marginal - delta),
        party_equal=party * (equal - delta),
        party_consensus=party * (0.5 * (person + marginal) - delta),
        party_agree=party * (np.sign(person) == np.sign(marginal)) * (odds(0.5 * (raw[0] + raw[1])) - delta),
    )


def evaluate(s, pred):
    ids, g, y, use, refs, parts = s
    n = len(y)
    common = np.isfinite(refs["fold"]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")]
    )
    assert common.sum() == 1048
    covered = np.zeros(len(ids) - n, bool)
    for file in (ART / "local_d14/shortlist").glob("*.csv"):
        if int(file.name[:2]) <= 15:
            f = pd.read_csv(file)
            np.testing.assert_array_equal(f.PassengerId, ids[n:])
            covered |= f.Transported.to_numpy() != (refs["test"] >= 0.5)
    assert covered.sum() == 94
    answers = {}
    for k, p in refs.items():
        sel = slice(n, None) if k == "test" else slice(None, n)
        order = np.bincount(g)[g[sel]]
        valid = use[sel] & np.isfinite(p)
        for name, d in changes(p, pred[k], order > 1).items():
            assert np.isfinite(d[valid]).all()
            d = np.where(valid, d, 0.0)
            row = answers.setdefault(name, {})
            if k == "test":
                edit = (odds(p) + d >= 0) != (p >= 0.5)
                row[k] = dict(
                    changed=int(edit.sum()),
                    new=int((edit & ~covered).sum()),
                    single=int((edit & (order == 1)).sum()),
                )
                continue
            stats = compare(y, p, d, np.flatnonzero(valid))
            stats["common_fixed"] = compare(y, p, d, np.flatnonzero(valid & common))["fixed"]
            stats["single"] = compare(y, p, d, np.flatnonzero(valid & (order == 1)))
            stats["party"] = compare(y, p, d, np.flatnonzero(valid & (order > 1)))
            stats["by_fold"] = [compare(y, p, d, q)["net"] for q in parts[k]]
            assert sum(stats["by_fold"]) == stats["net"]
            stats["orders"] = paired(g, y, p, np.where(valid, d, np.nan))
            row[k] = stats
    return answers, covered


def prepare():
    ids, g, y, _, refs, parts = setup()
    frame, truth, groups, check = load_manifest()
    for a, b in [(truth, y), (groups, g), (check, ids)]:
        np.testing.assert_array_equal(a, b)
    return ids, g, y, eligible(frame), refs, parts


def validate(s, pred, table, covered):
    ids, g, y, use, refs, parts = s
    n = len(y)
    party = use & (np.bincount(g)[g] > 1)
    common = np.isfinite(refs["fold"]) & np.logical_and.reduce(
        [(refs[k] >= 0.5) != y for k in ("fold", "alt", "fresh")]
    )
    previous = shortlist(data())
    still_wrong = common & np.all(previous["fold"] != y[None, :], axis=0)
    validation = {}
    corrected = []
    for k in parts:
        base = refs[k]
        valid = party[:n] & np.isfinite(base)
        new = np.where(valid, pred[k][0], base)
        row = table["party_person"][k].copy()
        del row["single"], row["party"]
        row["passengers"] = int(valid.sum())
        row["previously_uncorrected"] = int(np.sum(still_wrong & valid & ((new >= 0.5) == y)))
        corrected.append(valid & ((new >= 0.5) == y))
        if k in previous:
            # Use all comparable rows, including parties where 05 or 07
            # imputes a missing origin and this new approach abstains.
            good = np.isfinite(base)
            for name in (5, 7):
                old = previous[k][name - 1]
                row[f"vs_{name:02d}"] = int((((new >= 0.5) == y).astype(int) - (old == y))[good].sum())
            nets = []
            for seed in SEEDS:
                with np.load(ART / f"local_d14/cal_{seed}.npz") as z:
                    np.testing.assert_array_equal(z["ids"], ids[:n])
                    alt = expit(odds(base) + z["ref_" + k])
                nets.append(int((((new >= 0.5) == y).astype(int) - ((alt >= 0.5) == y))[valid].sum()))
            row["reassigned"] = nets
        else:
            uncovered = valid & ~np.isfinite(refs["fold"])
            row["net_omitted"] = int(
                (((new >= 0.5) == y).astype(int) - ((base >= 0.5) == y))[uncovered].sum()
            )
        validation[k] = row
    parent = refs["test"]
    p = np.where(party[n:], pred["test"][0], parent)
    edits = (p >= 0.5) != (parent >= 0.5)
    repeat = []
    for tag in SUBSAMPLES:
        q, v = read(s, tag)
        np.testing.assert_array_equal(q - n, np.flatnonzero(use[n:]))
        a = parent.copy()
        a[q - n] = v[0]
        repeat.append(edits & ((a >= 0.5) != (parent >= 0.5)))
    check = table["party_person"]["test"].copy()
    assert edits.sum() == check["changed"]
    check.update(
        passengers=int(party[n:].sum()),
        retained=np.sum(repeat, axis=1).tolist(),
        retained_all=int(np.sum(np.logical_and.reduce(repeat))),
        retained_all_new=int(np.sum(np.logical_and.reduce(repeat) & ~covered)),
        votes=np.bincount(np.sum(repeat, axis=0)[edits], minlength=5).tolist(),
    )
    return p, dict(
        validation=validation,
        test=check,
        common_fixed_all_partitions=int(np.sum(common & np.logical_and.reduce(corrected))),
    )


def release(s, p, report):
    ids, _, y, _, refs, _ = s
    parent = refs["test"]
    ids = ids[len(y) :]
    prior = archive(ids)
    directory = ART / "local_d14/shortlist"
    for file in directory.glob("*.csv"):
        if int(file.name[:2]) <= 15:
            prior[file.stem] = pd.read_csv(file).Transported.to_numpy()
    assert all(not np.array_equal(p >= 0.5, old) for old in prior.values())
    src = OUT / f"full_{SEED}.npz"
    method = "Use passenger-level Causilo with aggregate booking fields for observed Earth G passengers with no positive charges in bookings of size greater than one. Retain 59789584 for everyone else."
    evidence = dict(
        reference="59789584",
        exploratory=True,
        method=method,
        sources={str(src.relative_to(ROOT)): sha256(src)},
        details="reports/local_d14/cabin_party.json",
        validation=report["validation"],
    )
    packet = dict(ids=ids, parent=parent, old=parent, new=p, weight=1.0, recipe="increment")
    name = freeze("cabin_party", packet, evidence, batch="d14")
    folder = ART / name
    check = pd.read_csv(folder / "test_probabilities.csv")
    np.testing.assert_array_equal(check.PassengerId, ids)
    np.testing.assert_allclose(check.probability, p, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(check.probability, check.reload_probability)
    np.testing.assert_array_equal(pd.read_csv(folder / "submission.csv").Transported, p >= 0.5)
    dest = directory / "16_cabin_party.csv"
    copyfile(folder / "submission.csv", dest)
    assert sha256(dest) == sha256(folder / "submission.csv")
    report.update(candidate=name, sha256=sha256(dest), file=str(dest.relative_to(ROOT)))
    (REPORT / "cabin_party.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


def main(export=False):
    s = prepare()
    pred = predict(s)
    table, covered = evaluate(s, pred)
    (OUT / "screen.json").write_text(json.dumps(table, indent=2, allow_nan=False) + "\n")
    p, report = validate(s, pred, table, covered)
    print(json.dumps(report))
    report.update(
        reference="59789584",
        design="Historical selection on reused labels. After half-logit transfer to the whole cohort, compared full replacement only for multi-passenger bookings. Prefer the passenger head for primary, fresh and strong gains. Not scheduled.",
        control="Single-member predictions were identical for 441 and 17771 on all eight repeated splits. For test sensitivity, omit each of the four fresh folds from the fit and record retained edits.",
        shared="Historical primary, alternate and fresh all wrong. Previously uncorrected excludes all errors corrected on primary by 01 to 14. Candidate 15 targets payers only.",
        screen={
            name: {k: v["net"] if k != "test" else v["changed"] for k, v in row.items()}
            for name, row in table.items()
        },
    )
    if export:
        release(s, p, report)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--export", action="store_true")
    with threadpool_limits(1):
        main(parser.parse_args().export)
