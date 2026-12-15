"""Add a one-column service contrast to the 19-field aligned regional model."""

import json
import resource
import sys
import time
import numpy as np
from scipy.special import expit, logit
from threadpoolctl import threadpool_limits
from experiments.local_d15 import twelvefold as tw
from experiments.local_d14 import aligned_regional as ar
from experiments.local_d14.roster_contrasts import FEES

b = ar.booking3
PROTOCOL = "c21df56c"
OUT = tw.OUT.parent / PROTOCOL
NAMES = ("quarter", "half", "all_paid", "mix_original", "mix_new")
COEF = (-5, 2, 2, -10, -10)


def data():
    x, y, g, ids = b.load_manifest()
    assert "Transported" not in x
    cell = b.profiles(x, g)[0]
    tables, digest, _ = ar.tables(x, g)
    old = tables[1]
    assert old.shape[1] == 19 and list(FEES) == ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
    score = x[FEES].to_numpy(float) @ np.array(COEF)
    assert np.array_equal(np.isfinite(score), x[FEES].notna().all(axis=1).to_numpy())
    new = old.assign(service_contrast=score)
    return x, y, g, ids, cell, old, new, digest


def split(count, k, f, cell, y, ids, digest):
    t, q = np.flatnonzero(f != k), np.flatnonzero(f == k)
    folder = tw.OUT if count == 12 else tw.sixfold.OUT
    with np.load(folder / f"{k}_aligned.npz") as z:
        for key, value in dict(
            t=t, q=q, labels=y[t], ids=ids[q], seed=441, weights=b.WEIGHT, digest=digest
        ).items():
            ar.equal(z[key], value)
        old = z["p"]
    ar.equal(np.isfinite(old), cell[q] < 4)
    return t, q, old


def worker():
    import torch

    sys.path.insert(0, str(b.SOURCE / "packages"))
    from causilo.v1_5.execution import memory

    memory.EXECUTION_MEMORY_FRACTION = 0.12
    torch.set_num_threads(3)
    assert ar.sha256(b.SOURCE / "model.safetensors") == b.WEIGHT
    _, y, g, ids, cell, old, new, digest = data()
    start = time.monotonic()
    OUT.mkdir(exist_ok=True)
    for count in (6, 12):
        f = tw.folds(g, len(y)) % count
        for k in range(count):
            dest = OUT / f"{count}_{k}.npz"
            if dest.exists():
                continue
            t, q, ref = split(count, k, f, cell, y, ids, digest)
            assert not np.intersect1d(g[t], g[q]).size
            p = np.full(len(q), np.nan)
            delta = []
            for j in range(4):
                train = t[cell[t] == j]
                h = np.flatnonzero(cell[q] == j)
                idx = q[h]

                def predict(tab):
                    return b.forecast(tab.iloc[train], y[train], tab.iloc[idx], 441)[:, 1]

                if k == 0:
                    base = predict(old)
                    delta.append(np.max(np.abs(base - ref[h])))
                    np.testing.assert_allclose(base, ref[h], rtol=0, atol=5e-5)
                    ar.equal(base >= 0.5, ref[h] >= 0.5)
                p[h] = predict(new)
            ar.equal(np.isfinite(p), cell[q] < 4)
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
            np.savez_compressed(
                dest,
                t=t,
                q=q,
                ids=ids[q],
                labels=y[t],
                digest=digest,
                p=p,
                control=delta,
                coef=COEF,
                peak=peak,
            )
            print(
                count,
                k,
                len(t),
                len(q),
                np.round(delta, 7),
                round(peak),
                "MiB",
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )


def run():
    from experiments.local_d15.full_roster import cv, sc

    x, y, g, ids, cell, _, new, digest = data()
    n = len(y)
    f, final, _, sources = sc.inputs(y, g, ids)
    active = cell[:n] < 4
    paid = active & new.service_contrast.notna().to_numpy()[:n]
    groups = cell[:n]
    pairs = []
    native = []
    checks = {}
    for count, ref in zip([6, 12], final[1:], strict=True):
        a, u = np.full((2, n), np.nan)
        files = []
        for k in range(count):
            t, q, prior = split(count, k, f % count, cell, y, ids, digest)
            a[q] = prior
            assert not np.intersect1d(g[t], g[q]).size
            path = OUT / f"{count}_{k}.npz"
            with np.load(path) as z:
                for key, v in dict(t=t, q=q, ids=ids[q], labels=y[t], digest=digest, coef=COEF).items():
                    cv.equal(z[key], v)
                u[q] = z["p"]
                files.append(
                    dict(
                        sha256=ar.sha256(path),
                        peak_mib=round(float(z["peak"]), 1),
                        max_errors=z["control"].tolist(),
                    )
                )
        checks[count] = files
        assert len(files[0]["max_errors"]) == 4
        cv.equal(np.isfinite(u), active)
        assert np.all((u[active] > 0) & (u[active] < 1) & (a[active] > 0) & (a[active] < 1))
        d = logit(u) - logit(a)
        shifts = np.stack(
            [np.where(paid, 0.25 * d, 0), np.where(paid, 0.5 * d, 0), np.where(active, 0.25 * d, 0)]
        )
        updated = np.where(shifts == 0, ref, expit(logit(ref) + shifts))
        mix = np.where(paid, 0.75 * ref + 0.25 * np.stack([a, u]), ref)
        native.append((a[paid], u[None, paid]))
        pairs.append((ref, np.vstack([updated, mix])))
    stats, ok = cv.up.sleep_propensity.assess(y, g, pairs, NAMES)
    standalone, _ = cv.up.sleep_propensity.assess(y[paid], g[:n][paid], native, ["new"])
    correct = (final[1:] >= 0.5) == y
    for j, name in enumerate(NAMES):
        p = np.stack([v[j] for _, v in pairs])
        gain = ((p >= 0.5) == y).astype(int) - correct
        per_group = np.stack([gain[:, groups == k].sum(1) for k in range(4)])
        cv.equal(per_group.sum(0), gain.sum(1))
        stats[name].update(
            net_by_split=gain.sum(1).tolist(),
            by_group=per_group.tolist(),
            common_fixed=int((gain > 0).all(0).sum()),
            common_harmed=int((gain < 0).all(0).sum()),
        )
        print(name, gain.sum(1), flush=True)
    native = standalone["new"]
    a = stats[NAMES[0]]
    advance = bool(
        ok
        and min(a["net_by_split"]) > 0
        and min(a["by_split_log_gain"]) > 0
        and native["net"][0] > 0
        and native["log_gain"][0] > 0
    )
    out = dict(
        protocol=PROTOCOL,
        sources=sources,
        models=checks,
        weights=b.WEIGHT,
        coef=COEF,
        complete=int(paid.sum()),
        all_paid=int(active.sum()),
        native=native,
        results=stats,
        advance=advance,
        limits="Ratios fixed after inspecting earlier coefficient estimates. Both partitions reuse training outcomes for development. Query orders were held out of each fit.",
    )
    (cv.REPORT / "service_contrast.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    with threadpool_limits(3 if "--fit" in sys.argv else 1):
        worker() if "--fit" in sys.argv else run()
