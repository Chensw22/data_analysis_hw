"""Rebuild the scored density-ratio classifier and integrate over outcome-matched training receipts."""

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


def run(tags):
    x, y, g, ids = load_manifest()
    for name in CATEGORIES:
        x[name] = x[name].fillna("__MISSING__").astype(str)
    sleep = x.CryoSleep.to_numpy()
    cols = [*FEES, "TotalPaid"]
    OUT.mkdir(exist_ok=True)
    for tag in tags:
        source = ART / "receipt_pair_density_d05" / f"{tag}.npz"
        with np.load(source) as z:
            t, q, raw = z["t"], z["q"], z["prob"]
            donor = donor_permutation(g[t], y[t], sleep[t], 773)
            for key, val in (("ids", ids[q]), ("labels", y[t]), ("donors", ids[t[donor]])):
                np.testing.assert_array_equal(z[key], val)
        assert not np.intersect1d(g[t], g[q]).size
        path = OUT / f"{tag}.npz"
        if path.exists():
            with np.load(path) as z:
                assert z["source"].item() == sha256(source)
                np.testing.assert_array_equal(z["q"], q)
            continue
        rng = np.random.default_rng(694)
        states = np.unique(sleep[q]).astype(str)
        banks = np.empty((len(states), 2, 64), int)
        for i, sl in enumerate(states):
            for c in range(2):
                idx = t[(sleep[t] == sl) & (y[t] == c)]
                assert len(idx) > 0
                banks[i, c] = np.resize(rng.permutation(idx), 64)
        values = np.full((2, 2, 2, len(q)), np.nan)
        train = x.iloc[t].reset_index(drop=True)
        for arm, model in enumerate(classifiers(train, y[t], donor, cols)):
            np.testing.assert_allclose(model.predict_proba(x.iloc[q]), raw[arm], atol=1e-12, rtol=0)
            for i, sl in enumerate(states):
                positions = np.flatnonzero(sleep[q] == sl)
                for c in range(2):
                    receipts = x.iloc[banks[i, c]][cols].to_numpy()
                    for j in range(0, len(positions), 128):
                        ix = positions[j : j + 128]
                        query = x.iloc[np.repeat(q[ix], 64)].copy()
                        query[cols] = np.tile(receipts, (len(ix), 1))
                        p = model.predict_proba(query, thread_count=2)
                        ratio = (p[:, 2 * c + 1] / p[:, 2 * c]).reshape(len(ix), 2, 32).mean(2)
                        values[arm, :, c][:, ix] = ratio.T
        assert np.isfinite(values).all() and (values > 0).all()
        temp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            temp, source=sha256(source), q=q, ids=ids[q], bank=banks, states=states, mean=values
        )
        temp.replace(path)
        print(tag, len(q), flush=True)


if __name__ == "__main__":
    run(sys.argv[1:])
