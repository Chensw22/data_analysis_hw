"""Measure how the high-transport section on starboard affects other Earth G predictions."""

import os
import resource
import subprocess
import sys
import numpy as np
from threadpoolctl import threadpool_limits

from experiments.earth_zero_d14.worker import (
    OUT,
    SOURCE,
    ROOT,
    SEED,
    TAGS,
    WEIGHT,
    design,
    forecast,
    load_manifest,
    sha256,
    split,
)

NAMES = ["all", "cool", "placebo", "pooled"]


def context(x, g, ids, tag, y):
    active, (_, features, _) = design(x, g, ids)
    active &= x.Deck.eq("G").to_numpy(bool, na_value=False)
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    src = ROOT / f"artifacts/pulse_d14/feature_{tag}.npz"
    with np.load(src) as z:
        for k, v in dict(t=t, q=q, labels=y[t]).items():
            np.testing.assert_array_equal(z[k], v)
        inner = z["folds"]
        for fold in range(3):
            assert not np.intersect1d(g[t[inner == fold]], g[t[inner != fold]]).size
        exposure = z["score"]
    t, q = t[active[t]], q[active[q]]
    assert np.isfinite(exposure[np.r_[t, q]]).all()
    # Exclude whole orders even when there are small differences in cabin number.
    hot = np.unique(g[t[exposure[t] >= 0.2]])
    cool = t[~np.isin(g[t], hot)]
    star = x.Side.eq("S").to_numpy(bool, na_value=False)
    placebo = np.random.default_rng(20261215).choice(np.unique(g[t[star[t]]]), size=len(hot), replace=False)
    matched = t[~np.isin(g[t], placebo)]
    # Remove the raw coordinate for all fits, so any change comes from
    # which examples are included. The final control omits side too.
    features = features.drop(columns=["CabinNumber", "Deck", "same_Deck", "same_Side"])
    arms = [(features, t), (features, cool), (features, matched), (features.drop(columns="Side"), cool)]
    return t, q, exposure[q], arms, sha256(src)


def cache(tag):
    return OUT / f"censor_{tag}.npz"


def train(tag):
    import torch

    torch.set_num_threads(3)
    sys.path.insert(0, str(SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.25
    x, y, g, ids = load_manifest()
    t, q, score, arms, src = context(x, g, ids, tag, y)
    p = np.stack([forecast(X.iloc[s], y[s], X.iloc[q], SEED)[:, 1] for X, s in arms])
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    np.savez_compressed(
        cache(tag),
        ids=ids[q],
        t=t,
        q=q,
        labels=y[t],
        p=p,
        weights=WEIGHT,
        seed=SEED,
        score=score,
        feature=src,
        cool=arms[1][1],
        matched=arms[2][1],
        names=NAMES,
        peak_mib=peak,
    )
    print(tag, len(t), len(arms[1][1]), len(q), round(peak), "MiB", flush=True)


def run():
    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in sorted(TAGS, key=lambda k: 0 if k.startswith("fresh") else 1 if k.startswith("alt") else 2):
        if not cache(tag).exists():
            subprocess.run(
                [
                    str(ROOT / ".venv-tabpfn/bin/python"),
                    "-Bu",
                    "-m",
                    "experiments.earth_zero_d14.censor",
                    tag,
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )


def evaluate():
    import json
    from experiments.local_d14.complete import CACHE
    from experiments.local_d14.evaluate import ART, REPORT, odds, compare

    x, y, g, ids = load_manifest()
    len(y)
    with np.load(CACHE / "charges_sleep.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        mixed = z["chosen"]
        aligned = z["aligned"]
    with np.load(ART / "local_d14/reference.npz") as z:
        np.testing.assert_array_equal(z["ids"], ids)
        old = z["primary"]
    report = dict(
        method="Earth G with no observed positive charge. All four Causilo models omit cabin numbers. Compare all training orders with omitting the starboard peak, omitting the same count of random starboard orders, or removing the peak and ignoring side. Drop the whole order when any active training passenger's inner out-of-booking exposure reaches 0.2. Evaluate only outer queries below 0.2. Move half the specified log-odds contrast.",
        scope="Diagnostic only. The reference is the local Mars-sleeper candidate, with a separate aligned four-fold check and legacy replay. All validation orders were previously used in selection.",
        results={},
    )
    peaks = []
    for key, count in (("fresh", 4), ("alt", 5), ("fold", 5), ("test", 1)):
        scores = np.full((5, len(ids)), np.nan)
        for j in range(count):
            tag = "full" if key == "test" else key + str(j)
            t, q, exposure, arms, src = context(x, g, ids, tag, y)
            with np.load(cache(tag)) as z:
                for k, v in dict(
                    ids=ids[q],
                    t=t,
                    q=q,
                    labels=y[t],
                    weights=WEIGHT,
                    seed=SEED,
                    score=exposure,
                    feature=src,
                    cool=arms[1][1],
                    matched=arms[2][1],
                    names=NAMES,
                ).items():
                    np.testing.assert_array_equal(z[k], v)
                assert np.isnan(scores[:, q]).all() and np.all((z["p"] > 0) & (z["p"] < 1))
                scores[:, q] = np.vstack([exposure, z["p"]])
                peaks.append(float(z["peak_mib"]))
        exposure = scores[0]
        before, cool, placebo, pooled = odds(scores[1:])
        active = exposure < 0.2
        refs = {"legacy": old} if key == "fold" else {"mixed": mixed}
        if key == "fresh":
            refs["aligned"] = aligned
        report["results"][key] = {}
        for label, p in refs.items():
            i = np.flatnonzero(active)
            assert np.isfinite(p[i]).all()
            result = dict(rows=len(i), port=int((exposure[i] == 0).sum()))
            for name, change in dict(
                censor=cool - before,
                matched=cool - placebo,
                erase_side=pooled - cool,
                blend_cool=cool - odds(p),
                blend_pooled=pooled - odds(p),
            ).items():
                if key == "test":
                    result[name] = int(((odds(p[i]) + 0.5 * change[i] >= 0) != (p[i] >= 0.5)).sum())
                else:
                    result[name] = compare(y, p, 0.5 * change, i)
            report["results"][key][label] = result
            print(key, label, result["rows"], result["censor"], result["matched"])
    report["peak_mib"] = round(max(peaks))
    (REPORT / "censor.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(3):
        if sys.argv[1:] == ["--evaluate"]:
            evaluate()
        elif len(sys.argv) > 1:
            train(sys.argv[1])
        else:
            run()
