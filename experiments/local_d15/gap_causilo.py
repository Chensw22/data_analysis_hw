"""Restore the original Causilo supports and predict only missing queries plus controls."""

import json
import os
import resource
import subprocess
import sys
import time
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.local_d15 import mitra_extend as me
from experiments.lightpfn_d02.run import load_manifest, ROOT
from kaggle_workflow import sha256
from experiments.causilo_cluster_context_d02.geometry import distances

from experiments.local_d15.gap_scope import PREFIX, PROTOCOL, REMAINING, SIZES

ART = ROOT / "artifacts"
OUT = ART / "local_d15" / PROTOCOL
FOUR = ART / "causilo_four_member_context_d02"
EIGHT = ART / "causilo_eight_context_members_d03"
WEIGHT = ART / "causilo_d02/model.safetensors"
REPORT = ROOT / f"reports/local_d15/{PREFIX}_causilo.json"
equal = np.testing.assert_array_equal


def put(path, **data):
    if not path.exists():
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(path)
    with np.load(path) as saved:
        for name, v in data.items():
            equal(saved[name], v)


def prepare():
    from experiments.roster_cells_d14.worker import profiles

    x, y, g, ids = load_manifest()
    cell = profiles(x, g)[0]
    OUT.mkdir(exist_ok=True, parents=True)
    plans = list(me.plans(ids[: len(y)]))
    for k, t, q, new in plans:
        with np.load(ART / f"causilo_full_d02/fold{k}.npz") as z:
            roster = pd.Index(ids).get_indexer(z["ids"])
            assert (roster >= 0).all()
        ask = roster[np.isin(roster, new) & ((cell[roster] != 4) == REMAINING)]
        equal(len(ask), SIZES[k] if k < len(SIZES) else 0)
        if not len(ask):
            continue
        assert not np.intersect1d(g[t], g[np.r_[q, ask]]).size
        put(OUT / f"plan{k}.npz", t=t, q=q, ask=ask, ids=ids, g=g)
        print("plan", k, len(ask), flush=True)


def subsets(k):
    x, y, g, ids = load_manifest()
    with np.load(OUT / f"plan{k}.npz") as z:
        t, q, ask = z["t"], z["q"], z["ask"]
        equal(z["ids"], ids)
        equal(z["g"], g)
    assert not np.intersect1d(g[t], g[np.r_[q, ask]]).size
    d, a = distances(x, t, np.r_[q, ask])
    for c in range(-1, 6):
        if c < 0:
            support, old, rows = t, q, ask
            name = f"fold{k}_ordinary.npz"
        else:
            support = np.sort(t[np.argsort(d[:, c], kind="stable")[:2048]])
            old = q[a[: len(q)] == c]
            rows = ask[a[len(q) :] == c]
            name = f"fold{k}_cluster{c}.npz"
        with np.load(FOUR / name) as z:
            equal(z["train"], support)
            equal(z["query"], old)
            p = z["p"]
        path = FOUR / name if c < 0 else EIGHT / name
        if c >= 0:
            with np.load(path) as z:
                equal(z["q"], old)
                equal(z["ids"], ids[old])
                equal(z["source_sha256"].item(), sha256(FOUR / name))
                p = z["p"]
        if len(rows):
            idx = np.linspace(0, len(old) - 1, min(len(old), 8), dtype=int)
            assert len(idx)
            yield c, support, rows, old[idx], p[idx], path


def worker(k, c):
    import torch

    sys.path.insert(0, str(WEIGHT.parent / "packages"))
    from causilo import CausiloClassifier

    torch.set_num_threads(3)
    x, y, g, ids = load_manifest()
    _, t, ask, check, expected, path = next(v for v in subsets(k) if v[0] == c)
    q = np.r_[ask, check]
    assert not np.intersect1d(g[t], g[q]).size and len(q) <= 64
    spec = dict(mode="default") if c < 0 else dict(n_estimators=8)
    start = time.monotonic()
    model = CausiloClassifier(
        checkpoint_path=WEIGHT, device="cpu", random_state=441, max_context=2048, use_kv_cache=True, **spec
    )
    model.fit(x.iloc[t], y[t])
    p = model.predict_proba(x.iloc[q])[:, 1]
    check_p = p[len(ask) :]
    error = float(np.max(np.abs(check_p - expected)))
    peak = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024**2)
    print(k, c, len(ask), len(check), error, peak, round(time.monotonic() - start, 2), flush=True)
    assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
    np.testing.assert_allclose(check_p, expected, rtol=0, atol=5e-5)
    equal(check_p >= 0.5, expected >= 0.5)
    put(
        OUT / f"caus{k}_{c}.npz",
        ask=ask,
        ids=ids[ask],
        check=check,
        check_p=check_p,
        p=p[: len(ask)],
        source=sha256(path),
        mib=peak,
    )


def run():
    assert sha256(WEIGHT) == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    results = []
    workers = ROOT / ".venv-tabpfn"
    env = dict(os.environ, DYLD_LIBRARY_PATH=str(workers / "lib/python3.12/site-packages/torch/lib"))
    for k in range(len(SIZES)):
        with np.load(OUT / f"plan{k}.npz") as z:
            ask, ids = z["ask"], z["ids"]
        pred = np.full((2, len(ask)), np.nan)
        for c, t, rows, check, ref, path in subsets(k):
            sub = OUT / f"caus{k}_{c}.npz"
            if not sub.exists():
                subprocess.run(
                    [
                        str(workers / "bin/python"),
                        "-Bu",
                        "-m",
                        "experiments.local_d15.gap_causilo",
                        str(k),
                        str(c),
                    ],
                    cwd=ROOT,
                    env=env,
                    check=True,
                )
            with np.load(sub) as z:
                for key, v in dict(ask=rows, ids=ids[rows], check=check, source=sha256(path)).items():
                    equal(z[key], v)
                np.testing.assert_allclose(z["check_p"], ref, rtol=0, atol=5e-5)
                equal(z["check_p"] >= 0.5, ref >= 0.5)
                j = pd.Index(ask).get_indexer(rows)
                ix = int(c >= 0)
                assert np.min(j) >= 0 and np.isnan(pred[ix, j]).all()
                pred[ix, j] = z["p"]
                results.append(
                    dict(
                        fold=k,
                        cluster=c,
                        n=len(rows),
                        controls=len(check),
                        max_error=float(abs(z["check_p"] - ref).max()),
                        peak_mib=int(z["mib"]),
                        sha256=sha256(sub),
                    )
                )
        assert np.isfinite(pred).all()
        put(OUT / f"caus{k}.npz", ask=ask, ids=ids[ask], ordinary=pred[0], eight=pred[1])
    report = dict(
        protocol=PROTOCOL,
        ordinary_cluster=-1,
        checks=results,
        limits="Predictions use only the original outer support. The eight-member correction is evaluated in the selected cluster, and the ordinary prediction uses the entire training fold.",
    )
    REPORT.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(3 if len(sys.argv) == 3 else 1):
        if sys.argv[1:] == ["--prepare"]:
            prepare()
        elif len(sys.argv) == 3:
            worker(*map(int, sys.argv[1:]))
        else:
            run()
