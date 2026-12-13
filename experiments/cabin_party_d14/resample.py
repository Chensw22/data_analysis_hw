"""Nested deletion of one quarter of the training bookings of candidate 16.

The full deployment quartet was computed for the stability analysis. Rebuild
the partition inside each validation split, without any query bookings.
"""

import os
import subprocess
import sys
import json

import numpy as np
from threadpoolctl import threadpool_limits

from experiments.cabin_party_d14.worker import (
    ROOT,
    OUT,
    SOURCE,
    WEIGHT,
    SEED,
    TAGS,
    SUBSAMPLES,
    eligible,
    indices,
    design,
    forecast,
    load_manifest,
    sha256,
    split,
)


def groups(tag, g, active, n):
    support, q = indices(tag, g, active, n)
    train, _ = split(tag)
    _, order = np.unique(g[train], return_inverse=True)
    fold = np.random.default_rng(20261214).permutation(order.max() + 1) % 4
    assigned = np.full(n, -1)
    assigned[train] = fold[order]
    assert np.all(assigned[support] >= 0)
    subset = [support[assigned[support] != j] for j in range(4)]
    for t in subset:
        assert not np.intersect1d(g[t], g[q]).size
    return subset, q


def fit(tag):
    import torch

    sys.path.insert(0, str(SOURCE / "packages"))
    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    active = eligible(x)
    _, features = design(x, g, active)
    subsets, q = groups(tag, g, active, len(y))
    scores = np.stack([forecast(features.iloc[t], y[t], features.iloc[q], SEED)[:, 1] for t in subsets])
    data = {f"train{i}": t for i, t in enumerate(subsets)}
    data.update({f"y{i}": y[t] for i, t in enumerate(subsets)})
    np.savez_compressed(OUT / f"inner_{tag}.npz", q=q, ids=ids[q], p=scores, weights=WEIGHT, **data)
    print(tag, len(q), np.round(scores.std(0).mean(), 4), flush=True)


def run():
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in TAGS:
        if tag == "full" or (OUT / f"inner_{tag}.npz").exists():
            continue
        subprocess.run(
            [str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", "-m", "experiments.cabin_party_d14.resample", tag],
            env=env,
            cwd=ROOT,
            check=True,
        )


def predictions(s):
    from experiments.cabin_party_d14.evaluate import read

    ids, g, y, use, refs, _ = s
    n = len(y)
    result = {k: np.full((5, len(v)), np.nan) for k, v in refs.items() if k != "strong"}
    for tag in TAGS:
        subset, q = groups(tag, g, use, n)
        requested, first = read(s, tag)
        np.testing.assert_array_equal(q, requested)
        if tag == "full":
            key = "test"
            a = []
            for sub, t in zip(SUBSAMPLES, subset, strict=True):
                with np.load(OUT / f"{sub}_{SEED}.npz") as z:
                    np.testing.assert_array_equal(z["support"], t)
                r, v = read(s, sub)
                np.testing.assert_array_equal(q, r)
                a.append(v[0])
            reduced = np.stack(a)
        else:
            key = tag[:-1]
            with np.load(OUT / f"inner_{tag}.npz") as z:
                for col, v in dict(q=q, ids=ids[q], weights=WEIGHT).items():
                    np.testing.assert_array_equal(z[col], v)
                for i, t in enumerate(subset):
                    np.testing.assert_array_equal(z[f"train{i}"], t)
                    np.testing.assert_array_equal(z[f"y{i}"], y[t])
                reduced = z["p"]
        keep = np.isin(q, split(tag)[1])
        idx = q[keep] - n if key == "test" else q[keep]
        assert np.isnan(result[key][:, idx]).all()
        result[key][:, idx] = np.vstack([first[0], reduced])[:, keep]
    result["strong"] = result["fresh"]
    for k, v in refs.items():
        needed = use[n:] if k == "test" else use[:n]
        np.testing.assert_array_equal(np.isfinite(result[k]).all(0), needed & np.isfinite(v))
    return result


def rules(ref, models):
    first = models[0]
    agree = np.sum((models[1:] >= 0.5) == (first >= 0.5), axis=0)
    # The first two alternatives abstain on unstable full-fit decisions.
    yield "16", first
    yield "unanimous", np.where(agree == 4, first, ref)
    yield "three", np.where(agree >= 3, first, ref)
    yield "mean", models.mean(0)
    yield "vote", np.median(models, axis=0)


def evaluate():
    import pandas as pd
    from experiments.cabin_party_d14.evaluate import prepare
    from experiments.local_d14.evaluate import odds, compare, REPORT, ART
    from experiments.zone_d14.assess import paired

    s = prepare()
    ids, g, y, use, refs, parts = s
    n = len(y)
    scope = use & (np.bincount(g)[g] > 1)
    record = json.loads((REPORT / "cabin_party.json").read_text())
    base16 = pd.read_csv(ROOT / record["file"])
    np.testing.assert_array_equal(base16.PassengerId, ids[n:])
    history = np.zeros(len(ids) - n, bool)
    for file in (ART / "local_d14/shortlist").glob("*.csv"):
        if int(file.name[:2]) <= 16:
            f = pd.read_csv(file)
            np.testing.assert_array_equal(f.PassengerId, ids[n:])
            history |= f.Transported.to_numpy() != (refs["test"] >= 0.5)
    assert history.sum() == 122
    report = {}
    for k, v in predictions(s).items():
        p = refs[k]
        valid = (scope[n:] if k == "test" else scope[:n]) & np.isfinite(p)
        rows = np.flatnonzero(valid)
        first = np.where(valid, v[0], p)
        for label, raw in rules(p, v):
            row = report.setdefault(label, {})
            current = np.where(valid, raw, p)
            if k == "test":
                edit = (current >= 0.5) != (p >= 0.5)
                if label == "16":
                    np.testing.assert_array_equal(current >= 0.5, base16.Transported)
                row[k] = dict(
                    changed=int(edit.sum()),
                    vs16=int(np.sum((current >= 0.5) != (first >= 0.5))),
                    new=int(np.sum(edit & ~history)),
                )
                continue
            d = odds(current) - odds(p)
            stats = compare(y, p, d, rows)
            if label == "16":
                assert stats["net"] == record["validation"][k]["net"]
            stats["vs16"] = compare(y, first, odds(current) - odds(first), rows)
            stats["by_fold"] = [compare(y, p, d, q)["net"] for q in parts[k]]
            stats["orders"] = paired(g, y, p, np.where(valid, d, np.nan))
            assert sum(stats["by_fold"]) == stats["net"]
            row[k] = stats
    (OUT / "resample.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    for name, r in report.items():
        print(name, [(r[k]["net"], r[k]["log_gain"], r[k]["vs16"]["net"]) for k in parts], r["test"])


def combine():
    """Pair the unchanged 16 with each possible best without 05."""
    from shutil import copyfile
    import pandas as pd
    from experiments.cabin_party_d14.evaluate import prepare, predict
    from experiments.local_d14.evaluate import REPORT, ART
    from experiments.local_d14.overlap import shortlist
    from experiments.local_d14.shortlist import archive
    from experiments.zone_d14.run import data
    from online_iteration_d11 import freeze, replay

    s = prepare()
    ids, g, y, use, refs, parts = s
    n = len(y)
    masks = use & (np.bincount(g)[g] > 1)
    models = predict(s)
    history = shortlist(data())
    selectors = {0: "d13_neighborhood", 1: "d14_bills", 11: "d14_up", 12: "d14_bills_up"}
    report = dict(
        reference="59789584",
        selection="After 16, evaluated nested subsampling. Mean likelihood declined in all four comparisons. Use original 16 only if 05 did not enter the best scoring model. All labels reused.",
        resampling={},
        overlap={},
        candidates={},
    )
    stability = json.loads((OUT / "resample.json").read_text())
    for name, values in stability.items():
        report["resampling"][name] = {k: [values[k]["net"], values[k]["log_gain"]] for k in parts}
        report["resampling"][name]["test"] = values["test"]
    validation = {i: {} for i in selectors}
    for k, old in history.items():
        valid = np.isfinite(refs[k])
        parent = refs[k] >= 0.5
        scope = masks[:n] & valid
        first = np.where(scope, models[k][0] >= 0.5, parent)
        edits = first != parent
        zone = (old[4] != parent) & valid

        def tally(where):
            return dict(changed=int(where.sum()), net=int((2 * (parent[where] != y[where]) - 1).sum()))

        report["overlap"][k] = dict(
            shared=tally(edits & zone), only16=tally(edits & ~zone), only05=tally(zone & ~edits)
        )
        for i in selectors:
            before = parent if not i else old[i - 1]
            np.testing.assert_array_equal(before[scope], parent[scope])
            final = np.where(scope, first, before)
            correct = (final == y).astype(int)
            delta = correct - (parent == y)
            step = correct - (before == y)
            assert step[valid].sum() == stability["16"][k]["net"]
            validation[i][k] = dict(
                fixed=int(np.sum(valid & (delta == 1))),
                harmed=int(np.sum(valid & (delta == -1))),
                net=int(delta[valid].sum()),
                step=int(step[valid].sum()),
                by_fold=[int(delta[q].sum()) for q in parts[k]],
            )
    root = ART / "local_d14/shortlist"
    old = archive(ids[n:])
    for file in root.glob("*.csv"):
        if int(file.name[:2]) <= 16:
            frame = pd.read_csv(file)
            np.testing.assert_array_equal(frame.PassengerId, ids[n:])
            old[file.stem] = frame.Transported.to_numpy()
    baseline = refs["test"]
    target = np.where(masks[n:], models["test"][0], baseline)
    np.testing.assert_array_equal(target >= 0.5, old["16_cabin_party"])
    step = (target >= 0.5) != (baseline >= 0.5)
    z = old["05_zone"] != (baseline >= 0.5)
    report["overlap"]["test"] = dict(
        shared=int(sum(step & z)), only16=int(sum(step & ~z)), only05=int(sum(z & ~step))
    )
    for number, (i, source) in enumerate(selectors.items(), 16):
        pred = "proposal_" + source
        if i == 0:
            name = "proposal_d14_cabin_party"
            dest = root / "16_cabin_party.csv"
        else:
            a = ART / pred / "prediction_packet.npz"
            b = ART / "proposal_d14_cabin_party/prediction_packet.npz"
            with np.load(a) as f, np.load(b) as h:
                for z in (f, h):
                    np.testing.assert_array_equal(z["ids"], ids[n:])
                    np.testing.assert_array_equal(z["parent"], baseline)
                current = replay(f)
                np.testing.assert_allclose(replay(h), target, rtol=0, atol=1e-12)
            np.testing.assert_allclose(current[masks[n:]], baseline[masks[n:]], rtol=0, atol=1e-12)
            combined = np.where(masks[n:], target, current)
            labels = combined >= 0.5
            np.testing.assert_array_equal(step, labels != (current >= 0.5))
            assert not any(np.array_equal(labels, h) for h in old.values())
            key = source[4:] + "_cabin_party"
            evidence = dict(
                reference="59789584",
                exploratory=True,
                predecessor=pred,
                increment=int(step.sum()),
                sources={str(path.relative_to(ROOT)): sha256(path) for path in (a, b)},
                validation=validation[i],
                details="reports/local_d14/resample.json",
                method="Keep the predecessor on paying passengers and apply 16 on its disjoint unpaid scope.",
            )
            packet = dict(
                parent=baseline, ids=ids[n:], old=baseline, new=combined, weight=1.0, recipe="increment"
            )
            name = freeze(key, packet, evidence, batch="d14")
            dest = root / f"{number}_{key}.csv"
            copyfile(ART / name / "submission.csv", dest)
            np.testing.assert_array_equal(pd.read_csv(dest).Transported, labels)
            np.testing.assert_allclose(
                pd.read_csv(ART / name / "test_probabilities.csv").probability, combined, rtol=0, atol=1e-12
            )
            old[dest.stem] = labels
        assert sha256(dest) == sha256(ART / name / "submission.csv")
        report["candidates"][pred] = dict(
            proposal=name,
            sha256=sha256(dest),
            file=str(dest.relative_to(ROOT)),
            changes=int(np.sum(old[dest.stem] != (baseline >= 0.5))),
            validation=validation[i],
        )
    (REPORT / "resample.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] in TAGS:
        with threadpool_limits(3):
            fit(sys.argv[1])
    else:
        run()
        with threadpool_limits(1):
            evaluate()
            if "--export" in sys.argv:
                combine()
