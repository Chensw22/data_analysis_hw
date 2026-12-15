"""Fill in the fourth paid region needed for the historical aligned-price gate."""

import sys
import resource
import numpy as np
from threadpoolctl import threadpool_limits
from experiments.local_d14 import aligned_regional as ar

b = ar.booking3
OUT = b.ROOT / "artifacts/local_d15/2c3fa6ef"


def extra(x, y, g, ids, cell, model, digest):
    from experiments.local_d15 import mitra_extend as me
    from experiments.roster_cells_d14 import worker as rw

    out = OUT.parent / "b20f7d3c"
    out.mkdir(exist_ok=True)
    raw = rw.profiles(x, g)[1]
    with np.load(ar.CACHE / "matched_raw_4f32ddbb.npz") as paid:
        ar.equal(paid["ids"], ids)
        ar.equal(paid["digest"], digest)
        for k, t, q, missing in me.plans(ids[: len(y)]):
            ask = missing[cell[missing] != 4]
            table = np.full((2, len(ask)), np.nan)
            with np.load(rw.OUT / f"fold{k}.npz") as old:
                ar.equal(old["q"], q)
                ar.equal(old["labels"], y[t])
                ar.equal(old["t"], t)
                ar.equal(old["ids"], ids[q])
                ar.equal(old["weights"], b.WEIGHT)
                ar.equal(old["train_cell"], cell[t])
                ar.equal(old["cell"], cell[q])
                if "seeds" in old:
                    ar.equal(old["seeds"], [441, 441])
                before = old["pred"][1]
            a = np.full(len(q), np.nan)
            ar.equal(paid[f"q{k}"], q[cell[q] < 3])
            a[cell[q] < 3] = paid[f"p{k}"]
            with np.load(OUT / f"region{k}.npz") as other:
                ar.equal(other["rows"], q[cell[q] == 3])
                a[cell[q] == 3] = other["p"]
            audit = []
            for j, (tab, ref, count) in enumerate(((raw, before, 2), (model, a, 4))):
                for c in range(count):
                    active = cell[ask] == c
                    if not active.any():
                        continue
                    support = t[cell[t] == c]
                    check = np.flatnonzero(cell[q] == c)
                    query = np.r_[q[check], ask[active]]
                    assert not np.intersect1d(g[support], g[query]).size
                    p = b.forecast(tab.iloc[support], y[support], tab.iloc[query], 441)[:, 1]
                    table[j, active] = p[len(check) :]
                    control = p[: len(check)]
                    diff = np.max(abs(control - ref[check]))
                    print(k, j, c, len(check), diff, flush=True)
                    np.testing.assert_allclose(control, ref[check], atol=5e-5, rtol=0)
                    ar.equal(control >= 0.5, ref[check] >= 0.5)
                    if j == 1:
                        ar.equal(control >= 0.6, ref[check] >= 0.6)
                    audit.append([j, c, len(support), int(active.sum()), len(check), float(diff)])
            ar.equal(np.isfinite(table), np.stack([cell[ask] < 2, cell[ask] < 4]))
            path = out / f"cells{k}.npz"
            spec = dict(
                ask=ask,
                ids=ids[ask],
                train=t,
                labels=y[t],
                digest=digest,
                table=table,
                audit=np.asarray(audit),
            )
            if not path.exists():
                temp = path.with_suffix(".tmp.npz")
                np.savez_compressed(temp, **spec)
                temp.replace(path)
            with np.load(path) as saved:
                for field, value in spec.items():
                    ar.equal(saved[field], value)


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
    if sys.argv[1:] == ["--extend"]:
        return extra(x, y, g, ids, cell, model, digest)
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
