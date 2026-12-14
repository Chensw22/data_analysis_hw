"""Use held-order estimates of registration fields from charges to encode unusual fare profiles."""

import argparse
import json
import resource
import sys
import time
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.local_d14 import age_queries, booking3
from experiments.local_d14.roster_contrasts import CACHE, FEES, REPORT, profiles, sha256

SEED = 20270124
OUT = CACHE / "registration_ed375af4"
AUX = OUT / "features.npz"
TARGETS = ("age", "deck", "route")
ARMS = ("amount", "peaks", "shifted")
equal = np.testing.assert_array_equal


def categories(x):
    age = x.Age.to_numpy(float)
    return (
        np.where(np.isfinite(age), np.digitize(age, [18, 25]), -1),
        x.Deck.factorize(sort=True)[0],
        x.Destination.factorize(sort=True)[0],
    )


def feature_set(x, g):
    # No transport labels enter the four-fold auxiliary task.
    from catboost import CatBoostClassifier
    from experiments.local_d14 import bill_ratios, bill_response

    assert "Transported" not in x
    ordered, code = np.unique(g, return_inverse=True)
    fold = (np.random.default_rng(SEED).permutation(len(ordered)) % 4)[code]
    a = x[FEES].to_numpy(float)
    k = (a > 0).sum(1)
    amount = a.sum(1) + 0.5 * k
    labels = categories(x)
    features = np.full((len(ARMS), len(g), len(labels)), np.nan)
    report = {}
    for home, (peak, side) in bill_response.STEPS.items():
        ok = x.HomePlanet.eq(home).fillna(False).to_numpy(bool) & (amount > 0)
        i = np.flatnonzero(ok)
        target = report[home] = {}
        raw = np.c_[amount[i], k[i]]
        hits = np.zeros_like(features, dtype=bool)
        for h in range(4):
            bank = fold != h

            def more(step):
                offsets = [v + w for v in (-step, 0.0, step) for w in (0.0, side, -side)]
                count = bill_ratios.counts(g, amount, ok, offsets, ref=bank)[:, i].T
                return np.c_[raw, np.log1p(count)]

            designs = (raw, more(peak), more(peak + 0.01))
            for j, values in enumerate(labels):
                valid = values[i] >= 0
                t = valid & bank[i]
                q = valid & ~bank[i]
                assert not np.intersect1d(g[i[t]], g[i[q]]).size
                classes, idx = np.unique(values[i[t]], return_inverse=True)
                dest = np.searchsorted(classes, values[i[q]])
                equal(classes[dest], values[i[q]])
                for z, D in enumerate(designs):
                    model = CatBoostClassifier(
                        iterations=150,
                        depth=4,
                        learning_rate=0.07,
                        random_seed=SEED,
                        thread_count=1,
                        verbose=False,
                        allow_writing_files=False,
                    )
                    model.fit(D[t], idx)
                    p = model.predict_proba(D[q], thread_count=1)
                    equal(model.classes_, np.arange(len(classes)))
                    features[z, i[q], j] = np.log(p[np.arange(q.sum()), dest])
                    hits[z, i[q], j] = p.argmax(1) == dest
        for j, name in enumerate(TARGETS):
            active = i[labels[j][i] >= 0]
            lp = features[:, active, j]
            assert np.isfinite(lp).all() and (lp <= 0).all()
            target[name] = dict(
                rows=len(active),
                correct=hits[:, active, j].sum(1).tolist(),
                log_gain=(lp - lp[0]).sum(1).round(3).tolist(),
                by_fold=[(lp[1] - lp[0])[fold[active] == h].sum().round(3).item() for h in range(4)],
            )
        print(home, target, flush=True)
    equal(np.isnan(features[0]), np.isnan(features[1]))
    equal(np.isnan(features[0]), np.isnan(features[2]))
    return features, report


def prepare():
    x, _, g, ids = booking3.load_manifest()
    feat, scores = feature_set(x, g)
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(AUX, features=feat, ids=ids, group=g, seed=SEED, report=json.dumps(scores))


def worker(key):
    import torch

    sys.path.insert(0, str(booking3.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    torch.set_num_threads(3)
    memory.EXECUTION_MEMORY_FRACTION = 0.12
    assert sha256(booking3.SOURCE / "model.safetensors") == booking3.WEIGHT
    x, y, g, ids = booking3.load_manifest()
    assert "Transported" not in x and x.shape[1] == 15
    cell = profiles(x, g)[0]
    with np.load(AUX) as data:
        for field, val in dict(ids=ids, group=g, seed=SEED).items():
            equal(data[field], val)
        views = [x]
        for matrix in data["features"]:
            tab = x.copy()
            tab[["fee_" + k for k in TARGETS]] = matrix
            views.append(tab)
    start = time.monotonic()
    for k in range(3 if key == "new" else 4):
        t, q = age_queries.indices(key, g, len(y), k)
        assert not np.intersect1d(g[t], g[q]).size and t.max() < len(y)
        t = t[cell[t] < 4]
        q = q[cell[q] < 4]
        spec = dict(
            ids=ids[q], q=q, t=t, labels=y[t], seed=441, weights=booking3.WEIGHT, features=sha256(AUX)
        )
        path = OUT / f"{key}{k}.npz"
        if path.exists():
            with np.load(path) as z:
                for item, v in spec.items():
                    equal(z[item], v)
            continue
        pred = np.full((len(views), len(q)), np.nan)
        for j in range(4):
            a = t[cell[t] == j]
            b = np.flatnonzero(cell[q] == j)
            for r, tab in enumerate(views):
                pred[r, b] = booking3.forecast(tab.iloc[a], y[a], tab.iloc[q[b]], 441)[:, 1]
        assert ((pred > 0) & (pred < 1)).all()
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        np.savez_compressed(path, **spec, pred=pred, peak=peak)
        print(key, k, len(q), peak, "MiB", round(time.monotonic() - start, 1), "s", flush=True)


def panel(key, x, y, g, ids):
    from experiments.local_d14 import booking3_eval, late_transfer, payer_increment

    fold, parent, _ = late_transfer.inputs(key, ids, g, len(y))
    cell = profiles(x, g)[0]
    use = np.flatnonzero(cell[: len(y)] < 4)
    scores = np.full((4, len(y)), np.nan)
    peaks = []
    errs = []
    for k in np.unique(fold):
        a, b = age_queries.indices(key, g, len(y), k)
        equal(a, np.flatnonzero(fold != k))
        equal(b, np.flatnonzero(fold == k))
        t = a[cell[a] < 4]
        q = b[cell[b] < 4]
        with np.load(OUT / f"{key}{k}.npz") as z:
            for field, val in dict(
                ids=ids[q], q=q, t=t, labels=y[t], seed=441, weights=booking3.WEIGHT, features=sha256(AUX)
            ).items():
                equal(z[field], val)
            scores[:, q] = z["pred"]
            peaks.append(int(z["peak"]))
        if key == "aligned":
            frozen = payer_increment.local("fresh" + str(k), a, b, y, g, ids, cell)[0][cell[b] < 4]
            equal(frozen >= 0.5, scores[0, q] >= 0.5)
            errs.append(float(np.max(abs(frozen - scores[0, q]))))
    assert np.isfinite(scores[:, use]).all()
    raw, amount, main, shifted = scores[:, use]
    truth = y[use]
    wrong = ((raw >= 0.5) != truth) & ((parent[use] >= 0.5) != truth)
    right = ((raw >= 0.5) == truth) & ((parent[use] >= 0.5) == truth)
    out = dict(
        rows=len(use),
        peak_mib=max(peaks),
        max_reference_error=max(errs) if errs else None,
        correct=int(((raw >= 0.5) == truth).sum()),
        common_wrong=int(wrong.sum()),
        common_right=int(right.sum()),
    )
    for name, base, pred in (
        ("amount", raw, amount),
        ("peaks", raw, main),
        ("shifted", raw, shifted),
        ("peaks_over_amount", amount, main),
        ("peaks_over_shifted", shifted, main),
    ):
        r = booking3_eval.summary(truth, g[use], fold[use], base, pred)
        rec = out[name] = {k: r[k] for k in ("fixed", "harmed", "net", "by_fold", "correct", "log_gain")}
        rec["interval"] = r["orders"]["interval"]
        if name in ARMS:
            change = (raw >= 0.5) != (pred >= 0.5)
            rec.update(rescued=int((change & wrong).sum()), lost=int((change & right).sum()))
        print(key, name, rec, flush=True)
    return out


def run():
    x, y, g, ids = booking3.load_manifest()
    with np.load(AUX) as z:
        equal(z["ids"], ids)
        aux = json.loads(z["report"].item())
    panels = {k: panel(k, x, y, g, ids) for k in ("aligned", "new")}
    advance = all(
        record[model][metric] > 0
        for record in panels.values()
        for model in ("peaks", "peaks_over_amount")
        for metric in ("net", "log_gain")
    )
    if advance:
        panels["block"] = panel("block", x, y, g, ids)
    result = dict(
        protocol="ed375af4",
        auxiliary_order=ARMS,
        auxiliary=aux,
        limits="Auxiliary tasks use visible fields from the full roster, with orders held out. Prior development reused the same outcomes.",
        block_required=advance,
        panels=panels,
    )
    (REPORT / "bill_registration.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--fit", choices=age_queries.KEYS)
    args = cli.parse_args()
    with threadpool_limits(3 if args.fit else 1):
        if args.prepare:
            prepare()
        elif args.fit:
            worker(args.fit)
        else:
            run()
