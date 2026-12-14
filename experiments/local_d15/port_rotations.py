"""Vary only the cabin number for the same held-out passenger in a fixed global model."""

import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import stage_calibration as sc

cv, tw = sc.cv, sc.tw
b = cv.b
PROTOCOL = "8b69de3a"
OUT = tw.OUT.parent / PROTOCOL
NAMES = ("port", "half", "opposite", "starboard")


def roster(x, g):
    eligible = (cv.at.profiles(x, g)[0] == 4) & x.Deck.eq("G").fillna(False).to_numpy(bool)
    width = x.CabinNumber.where(x.Deck == "G").groupby(x.Side).max() + 1
    assert width.to_dict() == {"P": 1509, "S": 1501}
    return eligible, x.Side.map(width).fillna(0).to_numpy(int)


def rotate(frame, span):
    assert "Transported" not in frame and (span > 0).all()
    cab = frame.CabinNumber.to_numpy(float)
    assert ((cab >= 0) & (cab < span)).all()
    offset = np.rint(np.arange(4)[:, None] * span / 4).astype(int)
    moved = (cab + offset) % span
    changed = pd.concat([frame] * 4, ignore_index=True)
    changed["CabinNumber"] = moved.ravel()
    return changed


def source(count):
    return {3: b.output_dir(False, False, seed=cv.SEED), 6: cv.OUT, 12: tw.OUT}[count]


def refit(count, k):
    import torch

    torch.set_num_threads(3)
    x, y, g, ids = b.load_manifest()
    fold = tw.folds(g, len(y)) % count
    target, width = roster(x, g)
    t = np.flatnonzero(fold != k)
    held = np.flatnonzero(fold == k)
    q = held[target[held]]
    assert not np.intersect1d(g[t], g[held]).size
    variants = rotate(x.iloc[q], width[q])
    factory = b.model_factory("causilo_full")
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.12
    for seed in b.SEEDS:
        dest = OUT / f"{count}_{k}_{seed}.npz"
        if dest.exists():
            continue
        started = time.monotonic()
        with np.load(source(count) / f"{k}_{seed}.npz") as old:
            for key, data in dict(
                t=t, q=held, ids=ids[held], labels=y[t], weights=b.WEIGHT, seed=seed
            ).items():
                cv.equal(old[key], data)
            expected = old["p"][target[held]]
        model = factory().set_params(random_state=seed)
        assert model.max_context is None and model.mode == "default"
        model.fit(x.iloc[t], y[t])
        p = model.predict_proba(variants)[:, 1].reshape(4, len(q))
        del model
        assert np.all((p > 0) & (p < 1))
        peak = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20)
        diff = float(abs(p[0] - expected).max())
        print(
            count, k, seed, len(q), round(time.monotonic() - started, 1), "s", peak, "MiB", diff, flush=True
        )
        np.savez_compressed(
            dest, t=t, q=q, ids=ids[q], weights=b.WEIGHT, seed=seed, labels=y[t], p=p, peak=peak
        )


def generate(count):
    OUT.mkdir(exist_ok=True)
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(b.ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for k in range(count):
        if any(not (OUT / f"{count}_{k}_{seed}.npz").exists() for seed in b.SEEDS):
            subprocess.run(
                [str(b.ROOT / ".venv-tabpfn/bin/python"), "-Bu", "-m", __spec__.name, str(count), str(k)],
                cwd=b.ROOT,
                env=env,
                check=True,
            )


def rotations(count, x, y, g, ids):
    n = len(y)
    fold, table, _, hashes = sc.inputs(y, g, ids)
    f = fold % count
    stage = (3, 6, 12).index(count)
    final = table[stage]
    eligible, _ = roster(x, g)
    active = eligible[:n]
    port = x.Side.eq("P").fillna(False).to_numpy(bool)
    left = np.flatnonzero(active & port[:n])
    right = np.flatnonzero(active & ~port[:n])
    assert [len(left), len(right)] == [833, 847]
    with np.load(source(count) / "replay.npz") as z:
        original = z["global_pair"]
        ranked = z["ranked"]
        cv.equal(z["blend"][active], ranked[active])
    peak = 0
    recalculated = np.full((len(b.SEEDS), 4, n), np.nan)
    errors = []
    for k in range(count):
        t = np.flatnonzero(f != k)
        q = np.flatnonzero((f == k) & active)
        assert not np.intersect1d(g[t], g[q]).size
        for j, seed in enumerate(b.SEEDS):
            with (
                np.load(OUT / f"{count}_{k}_{seed}.npz") as a,
                np.load(source(count) / f"{k}_{seed}.npz") as ref,
            ):
                for key, v in dict(t=t, q=q, ids=ids[q], weights=b.WEIGHT, seed=seed, labels=y[t]).items():
                    cv.equal(a[key], v)
                peak = max(peak, int(a["peak"]))
                recalculated[j][:, q] = a["p"]
                cv.equal(ref["q"], np.flatnonzero(f == k))
                old = ref["p"][active[ref["q"]]]
                errors.append(float(abs(old - a["p"][0]).max()))
    cv.equal(np.isfinite(recalculated).all((0, 1)), active)
    p = recalculated.mean(0)
    np.testing.assert_allclose(p[0, active], original[active], atol=1e-4, rtol=0)
    assert max(errors) < 1e-4
    return final, ranked, f, left, right, recalculated, hashes, peak, max(errors)


def analyze(count):
    from experiments.local_d15.inner_size import paired

    x, y, g, ids = b.load_manifest()
    n = len(y)
    eligible, _ = roster(x, g)
    port = x.Side.eq("P").fillna(False).to_numpy(bool)
    final, ranked, _, left, right, recalculated, hashes, peak, discrepancy = rotations(count, x, y, g, ids)
    p = recalculated.mean(0)
    delta = p.mean(0) - p[0]
    # Only the global half of the blend changes. Preserve the actual regional and downstream corrections.
    pred = np.tile(final, (len(NAMES), 1))
    for j, i in enumerate((left, left, left, right)):
        diff = p[2, i] - p[0, i] if j == 2 else delta[i]
        inc = logit(ranked[i] + 0.5 * diff) - logit(ranked[i])
        pred[j, i] = expit(logit(final[i]) + (0.5 if j == 1 else 1) * inc)
    assert np.all((pred > 0) & (pred < 1))
    stats, _ = cv.up.sleep_propensity.assess(y, g, [(final, pred)], NAMES)
    diagnostics = {}
    for label, i in (("port", left), ("starboard", right)):
        native = paired(y, i, p[0], p.mean(0))
        seeds = [paired(y, i, s[0], s.mean(0)) for s in recalculated]
        diagnostics[label] = dict(
            train=len(i),
            test=int((eligible[n:] & (port[n:] == (label == "port"))).sum()),
            global_pair=native,
            individual=seeds,
            mean_span=float(np.ptp(p[:, i], axis=0).mean()),
            final=paired(y, i, final, pred[0 if label == "port" else -1]),
        )
    scores = diagnostics["port"]
    passed = all(scores[a][m] > 0 for a in ("global_pair", "final") for m in ("net", "log_gain"))
    summary = dict(
        protocol=PROTOCOL,
        folds=count,
        seed=cv.SEED,
        sources=hashes,
        seeds=b.SEEDS,
        max_native_discrepancy=discrepancy,
        peak_mib=peak,
        diagnostics=diagnostics,
        reference=int(np.sum((final >= 0.5) == y)),
        correct=((pred >= 0.5) == y).sum(1).tolist(),
        order=["estimate", "lower", "upper"],
        stats=stats,
        advance=passed,
        limits="Only the global model sees alternative positions. All comparisons are on reused development orders.",
    )
    print(count, diagnostics, passed, flush=True)
    (cv.REPORT / f"port_rotations_{count}.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    with threadpool_limits(3 if len(sys.argv) == 3 else 1):
        if len(sys.argv) == 3:
            refit(int(sys.argv[1]), int(sys.argv[2]))
        else:
            count = 3 if len(sys.argv) == 1 else int(sys.argv[1])
            generate(count)
            analyze(count)
