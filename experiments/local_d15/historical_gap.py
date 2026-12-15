"""Recover the eligibility gate, without imputing missing historical votes."""

import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits

from experiments.local_d15 import matched_down as md
from experiments.local_d15.matched_down import fr, kv, equal
from experiments.zone_d14.regional import distances, WEIGHTS

PROTOCOL = "0b286147"
OUT = kv.ma.mf.OUT.parent / PROTOCOL
ROOT = kv.ROOT
sv = kv.sv


def regional(tag, c, train, ask, *, directory=OUT):
    with np.load(sv.ORDINARY / f"{tag}_cluster{c}.npz") as old:
        equal(train, old["train"])
        check = old["query"][:8]
        expected = old["p"][: len(check)]
    query = np.r_[ask, check]
    dest = directory / f"{tag}_cluster{c}.npz"
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=directory) as tmp:
            plan = Path(tmp) / "plan.npz"
            output = Path(tmp) / "scores.npz"
            np.savez_compressed(plan, train=train, query=query)
            env = dict(
                os.environ,
                DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib"),
            )
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-B",
                    str(ROOT / "experiments/causilo_four_member_context_d02/predict_worker.py"),
                    str(plan),
                    str(output),
                    "cpu",
                ],
                env=env,
                check=True,
            )
            output.replace(dest)
    with np.load(dest) as z:
        equal(z["train"], train)
        equal(z["query"], query)
        p = z["p"].astype(float)
        peak = float(z["max_rss_mib"])
    diff = np.max(abs(p[len(ask) :] - expected))
    print(tag, c, len(ask), "check deviation", diff, "peak", round(peak), "MiB", flush=True)
    np.testing.assert_allclose(p[len(ask) :], expected, rtol=0, atol=5e-5)
    equal(p[len(ask) :] >= 0.5, expected >= 0.5)
    return p[: len(ask)], dict(
        cluster=int(c),
        new=len(ask),
        checked=len(check),
        error=float(diff),
        peak_mib=round(peak, 1),
        sha256=sv.sha256(dest),
    )


def partitions(x, y, g, ids, missing):
    assert sv.sha256(WEIGHTS) == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    OUT.mkdir(parents=True, exist_ok=True)
    plans = []
    for k, size in enumerate([38, 33, 35, 34]):
        tag = f"fold{k}"
        t, q = sv.get_rows(tag)
        with np.load(sv.ART / f"causilo_full_d02/{tag}.npz") as z:
            equal(z["train"], t)
            roster = pd.Index(ids).get_indexer(z["ids"])
        assert ((roster >= 0) & (roster < len(y))).all() and np.isin(q, roster).all()
        ask = roster[missing[roster]]
        assert len(ask) == size
        combined = np.r_[q, ask]
        assert len(np.unique(combined)) == len(combined) and not np.intersect1d(g[t], g[combined]).size
        first, second = sv.global_scores(tag, t, combined, ids)
        with np.load(sv.CACHE / f"same_vote_{tag}.npz") as z:
            for key, v in dict(t=t, q=q, ids=ids[q], labels=y[t]).items():
                equal(z[key], v)
            raw = np.full((3, len(combined)), np.nan)
            raw[:, : len(q)] = z["raw"]
            expected = dict(ranked=z["ranked"], food_density=z["stages"][-1])
        equal(raw[0, : len(q)], ((first + second) / 2)[: len(q)])
        raw[0] = (first + second) / 2
        d, r = distances(x, t, combined)
        logs = []
        for c in range(6):
            support = np.sort(t[np.argsort(d[:, c], kind="stable")[:2048]])
            with np.load(sv.ORDINARY / f"{tag}_cluster{c}.npz") as z:
                equal(z["train"], support)
                equal(z["query"], q[r[: len(q)] == c])
            idx = np.flatnonzero(r[len(q) :] == c) + len(q)
            if len(idx):
                raw[1, idx], record = regional(tag, c, support, combined[idx])
                logs.append(record)
        assert np.isfinite(raw[:2]).all()
        plans.append((t, combined, raw, expected, logs))
    return plans


def recover(x, y, g, ids, missing, *, certify=None):
    plans = partitions(x, y, g, ids, missing)
    cell = fr.cv.at.profiles(x, g)[0]
    fixed, _ = fr.rn.recover(x, ids)
    registered = x.Deck.notna().to_numpy(bool)
    pairs = list(zip(*(fr.rn.material(a, g, cell, registered) for a in (x, fixed)), strict=True))
    design = np.c_[
        fr.booking3_eval.inputs(x, g)[0],
        x.CabinNumber.to_numpy(),
        x.Side.eq("S").fillna(False).to_numpy(float),
    ]
    eligible = np.zeros(len(y), bool)
    seen = np.zeros(len(y), int)
    details = []
    for k, (t, q, raw, expected, logs) in enumerate(plans):
        n = len(expected["ranked"])
        old = q[:n]
        ask = q[n:]
        equal(cell[ask], np.full(len(ask), 4))
        assert not np.any(missing[old])
        scores = sv.submit_replay.predict(x, g, ids, t, y[t], q, raw)
        errors = {}
        for key, p in expected.items():
            errors[key] = float(np.max(abs(scores[key][:n] - p)))
            np.testing.assert_allclose(scores[key][:n], p, rtol=0, atol=1e-10)
        teacher = fr.booking3_eval.inner_teacher(design[t], g[t], y[t], np.arange(len(t)))
        shift = fr.rn.offsets(pairs, t, ask, y[t], teacher)[0][0]
        base = scores["ranked"][n:]
        final = expit(logit(scores["food_density"][n:]) + shift)
        equal(base, raw[:2, n:].mean(0))
        down = (base >= 0.5) & (final < 0.5)
        extra = {}
        if certify is not None:
            locked, audit = certify(x, g, ids, t, y[t], q, raw, scores, n, k, down)
            extra["late"] = audit
            down = down & ~locked
        seen[ask] += 1
        eligible[ask] = down
        details.append(
            dict(
                fold=k,
                original=len(old),
                recovered=len(ask),
                controls=logs,
                stage_error=errors,
                eligible=int(down.sum()),
                potential_harm=int(y[ask[down]].sum()),
                **extra,
            )
        )
        print("Recovered", k, errors, len(ask), int(down.sum()), flush=True)
    equal(seen, missing.astype(int))
    return eligible, details


if __name__ == "__main__":
    with threadpool_limits(1):
        md.run(PROTOCOL, recover)
