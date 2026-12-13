"""Encode cross-fitted deck-specific exposure as one additional column."""

import os
import resource
import sys
from threadpoolctl import threadpool_limits
import numpy as np

from experiments.roster_cells_d14.worker import (
    SOURCE,
    WEIGHT,
    SEED,
    ROOT,
    TAGS,
    sha256,
    split,
    load_manifest,
    profiles,
    forecast,
)

OUT = ROOT / "artifacts/pulse_d14"


def compute():
    from sklearn.model_selection import GroupKFold
    from experiments.solo_zones_d14.affinity import inputs, fit_offsets
    from experiments.exposure_d14.pulse import design, fit

    x, y, g, ids = load_manifest()
    fields, _ = inputs(x, g)
    s = design(x, g)
    _, active, _, _, height, coords = s

    def peak(rows, center, width):
        valid = rows[active[rows]]
        distance = (coords["normal"][valid] - height[valid] @ center) / (height[valid] @ width)
        score[rows] = 0.0
        score[valid] = np.exp(-0.5 * distance**2)

    for tag in sorted(TAGS, key=lambda k: not k.startswith("fresh")):
        path = OUT / f"feature_{tag}.npz"
        if path.exists():
            continue
        t, q = split(tag)
        score = np.full(len(ids), np.nan)
        assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
        split3 = GroupKFold(3, shuffle=True, random_state=20261214)
        folds = np.full(len(t), -1)
        for k, (a, b) in enumerate(split3.split(t, groups=g[t])):
            i, j = t[a], t[b]
            assert not np.intersect1d(g[i], g[j]).size
            offset = fit_offsets(fields, g, y, i, j)
            _, center, width = fit(s, i, j, y[i], offset, "free")
            peak(j, center, width)
            folds[b] = k
        with np.load(OUT / f"fitted_{tag}.npz") as z:
            for key, value in dict(t=t, q=q, labels=y[t], ids=ids[q]).items():
                np.testing.assert_array_equal(z[key], value)
            k = z["modes"].tolist().index("free")
            peak(q, z["centers"][k], z["widths"][k])
        assert np.isfinite(score[np.r_[t, q]]).all() and np.all(folds >= 0)
        np.savez_compressed(path, t=t, q=q, labels=y[t], ids=ids[q], folds=folds, score=score)
        print(tag, "encoded", flush=True)


def worker(tag):
    import torch

    torch.set_num_threads(3)
    sys.path.insert(0, str(SOURCE / "packages"))
    x, y, g, ids = load_manifest()
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    cell, features = profiles(x, g)
    with np.load(OUT / f"feature_{tag}.npz") as z:
        for k, a in dict(t=t, q=q, ids=ids[q], labels=y[t]).items():
            np.testing.assert_array_equal(z[k], a)
        fold = z["folds"]
        for k in range(3):
            assert not np.intersect1d(g[t[fold == k]], g[t[fold != k]]).size
        features["exposure"] = z["score"]
    p = np.full(len(q), np.nan)
    for k in range(6):
        train = t[cell[t] == k]
        where = np.flatnonzero(cell[q] == k)
        p[where] = forecast(features.iloc[train], y[train], features.iloc[q[where]], SEED)[:, 1]
    assert np.all((p > 0) & (p < 1))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    np.savez_compressed(
        OUT / f"context_{tag}.npz",
        p=p,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        seed=SEED,
        feature=sha256(OUT / f"feature_{tag}.npz"),
        weights=WEIGHT,
        cell=cell[q],
        peak_mib=peak,
    )
    print(tag, len(q), round(peak), "MiB", flush=True)


def run():
    import subprocess

    assert sha256(SOURCE / "model.safetensors") == WEIGHT
    env = dict(
        os.environ, DYLD_LIBRARY_PATH=str(ROOT / ".venv-tabpfn/lib/python3.12/site-packages/torch/lib")
    )
    for tag in sorted(TAGS, key=lambda k: not k.startswith("fresh")):
        if not (OUT / f"context_{tag}.npz").exists():
            subprocess.run(
                [str(ROOT / ".venv-tabpfn/bin/python"), "-Bu", "-m", "experiments.exposure_d14.context", tag],
                cwd=ROOT,
                env=env,
                check=True,
            )


def verify(tag, ids, y, g, cell):
    t, q = split(tag)
    assert t.max() < len(y) and not np.intersect1d(g[t], g[q]).size
    expected = dict(t=t, q=q, ids=ids[q], labels=y[t])
    path = OUT / f"feature_{tag}.npz"
    with np.load(path) as z:
        for k, v in expected.items():
            np.testing.assert_array_equal(z[k], v)
        fold = z["folds"]
        np.testing.assert_array_equal(np.unique(fold), np.arange(3))
        for k in range(3):
            assert not np.intersect1d(g[t[fold == k]], g[t[fold != k]]).size
        score = z["score"][np.r_[t, q]]
        assert np.all((score >= 0) & (score <= 1))
    with np.load(OUT / f"context_{tag}.npz") as z:
        for k, v in dict(**expected, seed=SEED, feature=sha256(path), weights=WEIGHT, cell=cell[q]).items():
            np.testing.assert_array_equal(z[k], v)
        p = z["p"]
        assert np.all((p > 0) & (p < 1))
    return p


def assessment(ids, g, y, cell):
    from scipy.special import expit
    from experiments.exposure_d14.pulse import MODES
    from experiments.local_d14.evaluate import compare

    n = len(y)
    result = dict(
        design="Fixed deck/side intercepts and a starboard Gaussian curve. None omits the curve, flat shares center and width, slant moves the center linearly with deck, shuffle uses a fixed permutation of heights, free uses independent centers and widths. People and absolute change the horizontal coordinate in slant.",
        added_column="Cross-fitted Gaussian exposure for deck and side, using free after observing controls. Three inner booking folds per outer training set. The offset tree omits cabin numbers, booking number and side and is itself fitted out of booking on the curve training orders.",
        panels={},
    )
    sources = {}
    for part, count in [("fresh", 4), ("alt", 5), ("fold", 5), ("test", 1)]:
        shell = {k: np.full(len(ids), np.nan) for k in (*MODES, "teacher", "before", "context")}
        peaks = []
        for i in range(count):
            tag = "full" if part == "test" else part + str(i)
            t, q = split(tag)
            with np.load(OUT / f"fitted_{tag}.npz") as z:
                for field, a in dict(t=t, q=q, ids=ids[q], labels=y[t], modes=MODES).items():
                    np.testing.assert_array_equal(z[field], a)
                assert np.isnan(shell["free"][q]).all()
                for mode in (*MODES, "teacher"):
                    shell[mode][q] = z[mode]
                j = MODES.index("free")
                peaks.append([z["centers"][j], z["widths"][j]])
            with np.load(OUT.parent / f"roster_cells_d14/{tag}.npz") as z:
                for field, a in dict(t=t, q=q, ids=ids[q], labels=y[t], cell=cell[q], weights=WEIGHT).items():
                    np.testing.assert_array_equal(z[field], a)
                shell["before"][q] = z["pred"][1]
            shell["context"][q] = verify(tag, ids, y, g, cell)
        ix = np.flatnonzero(np.isfinite(shell["free"]))
        assert len(ix) == dict(fresh=n, alt=n, fold=8532, test=len(ids) - n)[part]
        assert np.isfinite([v[ix] for v in shell.values()]).all()
        if part == "test":
            result["centers_and_widths_A_to_G"] = np.round(peaks[0], 4).tolist()
            result["test_changed_native"] = int(
                ((shell["context"][ix] >= 0.5) != (shell["before"][ix] >= 0.5)).sum()
            )
            sources[part] = shell["context"][n:]
            continue
        stats = {}
        for k in (*MODES, "teacher"):
            r = compare(y, expit(shell["none"]), shell[k] - shell["none"], ix)
            r["correct"] = int(((shell[k][ix] >= 0) == y[ix]).sum())
            stats[k] = r
        before, after = shell["before"], shell["context"]
        stats["context"] = compare(y, before, np.log(after / (1 - after)) - np.log(before / (1 - before)), ix)
        stats["context"]["correct"] = int(((after[ix] >= 0.5) == y[ix]).sum())
        result["panels"][part] = stats
        sources[part] = after[:n]
    return result, {k: np.r_[sources[k], sources["test"]] for k in ("fresh", "alt")}


if __name__ == "__main__":
    with threadpool_limits(3):
        if len(sys.argv) > 1:
            worker(sys.argv[1])
        else:
            with threadpool_limits(1):
                compute()
            run()
