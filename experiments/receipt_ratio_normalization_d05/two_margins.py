"""Scale both margins of a learned joint-to-product density ratio on training-only reference grids."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.catboost_single_missing_d03.run import CATEGORIES, FEES
from experiments.lightpfn_d02.run import load_manifest
from experiments.receipt_pair_density_d05.worker import classifiers, donor_permutation
from kaggle_workflow import sha256

ART = ROOT / "artifacts"
OUT = ART / "receipt_ratio_normalization_d05"


def scale(matrix):
    v = np.ones(matrix.shape[1])
    for it in range(256):
        u = 1 / (matrix @ v / len(v))
        v = 1 / (u @ matrix / len(u))
        balanced = u[:, None] * matrix * v[None, :]
        err = max(abs(balanced.mean(1) - 1).max(), abs(balanced.mean(0) - 1).max())
        if err < 1e-10:
            return u, v, it + 1, err
    raise ValueError(f"Reference grid failed marginal constraints, residual {err}")


def ratios(model, table, cols, registrations, receipts, c, shape):
    query = table.iloc[registrations].copy()
    query[cols] = table.iloc[receipts][cols].to_numpy()
    p = model.predict_proba(query, thread_count=2)
    return (p[:, 2 * c + 1] / p[:, 2 * c]).reshape(shape)


def run(tags):
    x, y, g, ids = load_manifest()
    for name in CATEGORIES:
        x[name] = x[name].fillna("__MISSING__").astype(str)
    cols = [*FEES, "TotalPaid"]
    sleep = x.CryoSleep.to_numpy()
    for tag in tags:
        src = OUT / f"{tag}.npz"
        dest = OUT / f"{tag}_both.npz"
        with np.load(src) as p, np.load(ART / "receipt_pair_density_d05" / f"{tag}.npz") as z:
            t, q, raw = z["t"], z["q"], z["prob"]
            np.testing.assert_array_equal(p["q"], q)
            np.testing.assert_array_equal(p["ids"], ids[q])
            states, banks, mean = np.unique(sleep[q]).astype(str), p["bank"], p["mean"]
            np.testing.assert_array_equal(sleep[banks], np.broadcast_to(states[:, None, None], banks.shape))
        if dest.exists():
            with np.load(dest) as z:
                assert z["source"].item() == sha256(src)
                np.testing.assert_array_equal(z["ids"], ids[q])
            continue
        assert not np.intersect1d(g[t], g[q]).size
        donor = donor_permutation(g[t], y[t], sleep[t], 773)
        rng = np.random.default_rng(1521)
        rb = np.empty_like(banks)
        for i, sl in enumerate(states):
            for c in range(2):
                sel = t[(sleep[t] == sl) & (y[t] == c)]
                rb[i, c] = np.resize(rng.permutation(sel), 64)
        shifts = np.full((2, 2, len(q)), np.nan)
        diag = []
        for arm, model in enumerate(classifiers(x.iloc[t].reset_index(drop=True), y[t], donor, cols)):
            np.testing.assert_allclose(model.predict_proba(x.iloc[q]), raw[arm], rtol=0, atol=1e-12)
            for i, sl in enumerate(states):
                pos = np.flatnonzero(sleep[q] == sl)
                for c in range(2):
                    regs, receipts = rb[i, c], banks[i, c]
                    matrix = ratios(model, x, cols, np.repeat(regs, 64), np.tile(receipts, 64), c, (64, 64))
                    u, v, n, error = scale(matrix)
                    diag.append([arm, i, c, n, error])
                    for j in range(0, len(pos), 128):
                        ix = pos[j : j + 128]
                        rows = ratios(
                            model, x, cols, np.repeat(q[ix], 64), np.tile(receipts, len(ix)), c, (len(ix), 64)
                        )
                        columns = ratios(
                            model, x, cols, np.tile(regs, len(ix)), np.repeat(q[ix], 64), c, (len(ix), 64)
                        )
                        np.testing.assert_allclose(
                            rows.mean(1), mean[arm, :, c][:, ix].mean(0), rtol=1e-12, atol=1e-12
                        )
                        shifts[arm, c, ix] = -np.log(rows @ v / 64) - np.log(columns @ u / 64)
        assert np.isfinite(shifts).all()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp, source=sha256(src), q=q, ids=ids[q], registration_bank=rb, shift=shifts, diagnostics=diag
        )
        tmp.replace(dest)
        print(tag, flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
