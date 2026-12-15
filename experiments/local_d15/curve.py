"""Paired evaluation of the same predictors with two thirds or five sixths of orders."""

import json
import sys
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.causilo_cluster_context_d02.geometry import distances
from experiments.local_d14 import age_transfer as at, submit_replay as replay
from experiments.local_d15.sixfold import SEED, PROTOCOL, OUT, b, equal, folds
from experiments.local_d15.child_sleep import REPORT

up = at.up


def read_bases(x, y, g, ids, fold, cell, digest, *, out=OUT, source=None, nested=True):
    first, second, earth, region, aligned = np.full((5, len(y)), np.nan)
    peaks = []
    retained = np.full(len(y), -1, int) if nested else None
    if source is None:
        source = b.output_dir(False, False, seed=SEED)
    parent_count = len(np.unique(fold)) // 2
    assert b.sha256(b.SOURCE / "model.safetensors") == b.WEIGHT
    for k in np.unique(fold):
        t, q = np.flatnonzero(fold != k), np.flatnonzero(fold == k)
        assert not np.intersect1d(g[t], g[q]).size
        for tag, dest in zip((*b.SEEDS, 0, "aligned"), (first, second, earth, aligned), strict=True):
            ask = q[cell[q] < 2] if tag == 0 else q
            with np.load(out / f"{k}_{tag}.npz") as z:
                for key, val in dict(
                    t=t,
                    q=ask,
                    ids=ids[ask],
                    labels=y[t],
                    seed=441 if tag == "aligned" else tag,
                    weights=b.WEIGHT,
                ).items():
                    equal(z[key], val)
                if tag == "aligned":
                    equal(z["digest"], digest)
                dest[ask] = z["p"]
                peaks.append(float(z["peak"]))
        distance, route = distances(x, t, q)
        for j in range(6):
            train = np.sort(t[np.argsort(distance[:, j], kind="stable")[:2048]])
            ask = q[route == j]
            with np.load(out / f"regional_{k}_{j}.npz") as z:
                equal(z["train"], train)
                equal(z["query"], ask)
                assert np.isnan(region[ask]).all()
                region[ask] = z["p"]
                peaks.append(float(z["max_rss_mib"]))
            if not nested:
                continue
            for h in range(6):
                with np.load(source / f"regional_{k % parent_count}_{h}.npz") as old:
                    rows = np.intersect1d(ask, old["query"])
                    assert (retained[rows] == -1).all() and np.all(
                        fold[old["train"]] % parent_count != k % parent_count
                    )
                    retained[rows] = len(np.intersect1d(train, old["train"]))
    if nested:
        assert np.all((retained >= 0) & (retained <= 2048))
    for score, mask in [
        (first, cell >= 0),
        (second, cell >= 0),
        (earth, cell < 2),
        (region, cell >= 0),
        (aligned, cell < 4),
    ]:
        equal(np.isfinite(score), mask[: len(y)])
        assert np.all((score[np.isfinite(score)] > 0) & (score[np.isfinite(score)] < 1))
    return [(first + second) / 2, region, earth], aligned, round(max(peaks)), retained


def price_signal(y, g, f, aligned, joint):
    rows, arrays = joint
    n = len(y)
    score = np.full(n, np.nan)
    r = rows[rows < n]
    equal(r, rows[: len(r)])
    for k in np.unique(f):
        t, q = np.flatnonzero(f[r] != k), np.flatnonzero(f[r] == k)
        assert not np.intersect1d(g[r[t]], g[r[q]]).size
        score[r[q]] = up.pooled_states.fit(arrays, t, q, y[r[t]], "joint")[0]
    assert np.isfinite(aligned[r]).all()
    return np.where(np.minimum(aligned, score) >= 0.60, (score + aligned) / 2, np.nan)


def upgrade(old, raw, price):
    origin = np.max(np.stack([raw[0], raw[1], old["ranked"], old["food_density"]]), axis=0)
    return np.where((origin < 0.5) & np.isfinite(price), price, old["food_density"])


def reference(x, y, g, ids, base, f, cell, digest, joint):
    with np.load(b.output_dir(False, False, seed=SEED) / "replay.npz") as z:
        equal(z["fold"], f)
        equal(z["ids"], ids[: len(y)])
        old = {key: z[key] for key in replay.CHECKPOINTS}
    raw = up.source("new", x, y, g, ids)[1][2]
    aligned = np.full(len(y), np.nan)
    for k in range(3):
        spec = up.ar.specs("new", k, y, g, ids, cell, digest)
        with np.load(up.ar.OUT / f"new{k}.npz") as z:
            for name, val in spec.items():
                equal(z[name], val)
            aligned[spec["q"]] = z["scores"][1]
    equal(raw[0], old["global_pair"])
    np.testing.assert_allclose(old["blend"], (raw[0] + raw[1]) / 2, atol=1.0e-12, rtol=0)
    price = price_signal(y, g, f, aligned, joint)
    old["upward_prices"] = upgrade(old, raw, price)
    known = base[up.PANELS.index("new")]
    np.testing.assert_allclose(old["upward_prices"], known, atol=1.0e-10, rtol=0)
    equal(old["upward_prices"] >= 0.5, known >= 0.5)
    print("confirmed 3-fold", int(((known >= 0.5) == y).sum()), flush=True)
    return old, raw, price


def summarize(y, g, fold, cell, base, old, new, peak):
    n = len(y)

    def hit(p):
        return (p >= 0.5) == y

    def result(p, q, mask):
        a, b = hit(p)[mask], hit(q)[mask]
        log = np.log(np.where(y, q / p, (1 - q) / (1 - p)))
        return dict(
            n=len(a),
            before=int(a.sum()),
            after=int(b.sum()),
            fixed=int((~a & b).sum()),
            harmed=int((a & ~b).sum()),
            net=int(b.sum() - a.sum()),
            log_gain=round(float(log[mask].sum()), 4),
        )

    stages = {k: result(old[k], new[k], slice(None)) for k in old}
    p, q = old["upward_prices"], new["upward_prices"]
    stats = up.sleep_propensity.calibration_average.uncertainty(g[:n], y, p[None], q[None, None])[0]
    equal(stats[0, 0], stages["upward_prices"]["net"])
    error = ~hit(base).any(0)
    assert error.sum() == 903 and (error & (cell[:n] == 4)).sum() == 384
    by_cell = []
    for k in range(6):
        use = cell[:n] == k
        by_cell.append(
            dict(
                cell=k,
                **result(p, q, use),
                common_before=int(error[use].sum()),
                repaired=int((error & hit(q) & use).sum()),
            )
        )
    folds = [result(p, q, fold == k) for k in range(6)]
    assert sum(r["net"] for r in folds) == sum(r["net"] for r in by_cell) == stages["upward_prices"]["net"]
    return dict(
        protocol=PROTOCOL,
        seed=SEED,
        train_orders=int(len(np.unique(g[:n]))),
        test_order_intersection=int(len(np.intersect1d(g[:n], g[n:]))),
        peak_worker_mib=peak,
        stages=stages,
        by_cell=by_cell,
        by_fold=folds,
        order=["mean", "lower", "upper"],
        net=stats[0].tolist(),
        log_gain=stats[1].tolist(),
        accuracy_pct=round(float(100 * hit(q).mean()), 5),
        remaining_errors=int((~hit(q)).sum()),
        needed_to_98=int(np.ceil(n * 0.98) - hit(q).sum()),
        common_repaired=int((hit(q) & error).sum()),
        prior_unanimous_correct_lost=int((~hit(q) & hit(base).all(0)).sum()),
        limits="Paired predictions on reused development outcomes. Every fitted model omits each query's entire order. Fits share orders across folds. Intervals condition on these predictions. No public score used as a training label.",
    )


def run(check=False):
    x, y, g, ids, base = at.inputs()
    n = len(y)
    assert not np.intersect1d(g[:n], g[n:]).size
    cell = at.profiles(x, g)[0]
    f = folds(g, n)
    digest = up.ar.tables(x, g)[1]
    joint = up.pooled_states.design(x, g)
    old, old_raw, old_price = reference(x, y, g, ids, base, f % 3, cell, digest, joint)
    if check:
        print(summarize(y, g, f, cell, base, old, old, 0)["net"])
        return
    raw, aligned, peak, retained = read_bases(x, y, g, ids, f, cell, digest)
    new = replay.crossfit(x, y, g, ids, f, raw)
    price = price_signal(y, g, f, aligned, joint)
    new["upward_prices"] = upgrade(new, raw, price)
    report = summarize(y, g, f, cell, base, old, new, peak)
    report["regional_support"] = dict(
        fixed_size=2048,
        mean_retained=round(float(retained.mean()), 3),
        median_retained=float(np.median(retained)),
        less_than_half=int((retained < 1024).sum()),
        min=int(retained.min()),
        max=int(retained.max()),
    )
    dest = OUT / "replay.npz"
    np.savez_compressed(
        dest,
        ids=ids[:n],
        fold=f,
        retained=retained,
        bases=np.stack([old_raw, raw]),
        price=np.stack([old_price, price]),
        **new,
    )
    report.update(cache=str(dest.relative_to(b.ROOT)), sha256=b.sha256(dest))
    print(report, flush=True)
    (REPORT / "sixfold.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(1):
        run("--check" in sys.argv)
