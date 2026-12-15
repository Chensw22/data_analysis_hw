"""Fill in the fourth paid region needed for the historical aligned-price gate."""

import sys
import resource
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_regional as ar

b = ar.booking3
OUT = b.ROOT / "artifacts/local_d15/2c3fa6ef"


def run():
    import torch

    sys.path.insert(0, str(b.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.12
    torch.set_num_threads(3)
    assert b.sha256(b.SOURCE / "model.safetensors") == b.WEIGHT
    x, y, g, ids = b.load_manifest()
    cell = ar.profiles(x, g)[0]
    tables, digest, _ = ar.tables(x, g)
    model = tables[1]
    assert "Transported" not in model and model.shape[1] == 19
    OUT.mkdir(parents=True, exist_ok=True)
    for k in (-1, 0, 1, 2, 3, 4):
        if k < 0:
            t, q = np.arange(len(y)), np.arange(len(y), len(ids))
        else:
            with np.load(b.ROOT / f"artifacts/tabicl_hierarchical_regions_d04/fold{k}_geometry.npz") as z:
                t, q = z["train"], z["q"]
        assert not np.intersect1d(g[t], g[q]).size
        train = t[cell[t] == 3]
        rows = q[cell[q] == 3]
        path = OUT / f"region{k}.npz"
        spec = dict(
            train=train,
            rows=rows,
            ids=ids[rows],
            labels=y[train],
            digest=digest,
            seed=441,
            checkpoint=b.WEIGHT,
        )
        if not path.exists():
            p = b.forecast(model.iloc[train], y[train], model.iloc[rows], 441)[:, 1]
            assert np.all((p > 0) & (p < 1))
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            temp = path.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **spec, p=p, peak=peak)
            temp.replace(path)
        with np.load(path) as z:
            for item, value in spec.items():
                ar.equal(z[item], value)
            p = z["p"]
            print(k, len(train), len(rows), round(float(z["peak"])), flush=True)
        if k < 0:
            with np.load(ar.OUT / "test.npz") as old:
                ar.equal(old["ids"], ids)
                ref = old["scores"][1, cell[q] == 3]
                print("full delta", np.max(abs(p - ref)), flush=True)
                np.testing.assert_allclose(p, ref, atol=1e-6, rtol=0)
                ar.equal(p >= 0.6, ref >= 0.6)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
