"""Double the exact cell contribution of neighboring rows while preserving the global Comb context."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from threadpoolctl import threadpool_limits
from experiments.editable_booking_context_d05 import run as editable
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "comb_local_weight_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("doubled", "versus_linear_pool")


def plan(raw, y, t, q):
    from experiments.causilo_cluster_context_d02.run import distances

    d, groups = distances(raw, t, q)
    order = np.argsort(d, axis=0, kind="stable")[:2048].T
    home = raw.HomePlanet.astype(object).fillna("?").to_numpy()[t]
    perm = np.arange(len(t))
    rng = np.random.default_rng(70193)
    for ix in (
        pd.DataFrame(dict(home=home, label=y[t])).groupby(["home", "label"], sort=True).indices.values()
    ):
        perm[ix] = rng.permutation(ix)
    np.testing.assert_array_equal(y[t[order]], y[t[perm[order]]])
    np.testing.assert_array_equal(home[order], home[perm[order]])
    # A single bijection preserves all intersections as well as each size.
    np.testing.assert_array_equal(np.sort(perm), np.arange(len(t)))
    return groups, np.stack([t[order], t[perm[order]]])


def run(tag, raw, x, y, g, ids, factory):
    t, q = get_rows(tag)
    assert not np.isin(g[t], g[q]).any()
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        read(tag, ids, y, t, q)
        return
    route, banks = plan(raw, y, t, q)
    global_model = factory(
        checkpoint=editable.RELEASE,
        n_estimators=4,
        batch_size=1,
        device="cpu",
        use_amp=False,
        random_state=441,
        cell_m=1024,
    )
    global_model.fit(x.iloc[t], y[t])
    base = editable.probability(global_model, x, q)
    assert global_model.n_fit_rows_ == len(t) and global_model.editable_
    if (editable.OUT / f"{tag}.npz").exists():
        old, _ = editable.read(tag, ids, y, t, q)
        np.testing.assert_allclose(old[0], base, rtol=0, atol=1e-5)
    result = np.full((2, 2, len(q)), np.nan)
    for a, support in enumerate(banks):
        for region, s in enumerate(support):
            which = np.flatnonzero(route == region)
            if not len(which):
                continue
            local = global_model.empty_like().add(x.iloc[s], y[s])
            result[a, 0, which] = editable.probability(local, x, q[which])
            extra = global_model.empty_like().merge(global_model).merge(local)
            assert extra.n_rows_ == len(t) + len(s)
            result[a, 1, which] = editable.probability(extra, x, q[which])
            if region == 0:
                other = local.merge(global_model)
                for v, w in zip(other.batches_, extra.batches_, strict=True):
                    np.testing.assert_array_equal(v.count.numpy(), w.count.numpy())
                    np.testing.assert_array_equal(v.total.numpy(), w.total.numpy())
                spots = which[np.linspace(0, len(which) - 1, min(11, len(which)), dtype=int)]
                np.testing.assert_allclose(
                    editable.probability(other, x, q[spots]), result[a, 1, spots], atol=3e-5, rtol=0
                )
            del local, extra
    assert np.isfinite(result).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        base=base,
        p=result,
        route=route,
        support=banks,
        support_labels=y[banks],
        protocol=sha256(REPORT / "protocol.json"),
        model=sha256(editable.REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(q), flush=True)


def read(tag, ids, y, t, q):
    tr, qu = get_rows(tag)
    np.testing.assert_array_equal(t, tr)
    np.testing.assert_array_equal(q, qu)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("model", sha256(editable.REPORT / "protocol.json")),
            ("protocol", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[k], v)
        s = z["support"]
        assert s.shape == (2, 6, 2048) and np.isin(s, t).all()
        np.testing.assert_array_equal(z["support_labels"], y[s])
        np.testing.assert_array_equal(y[s[0]], y[s[1]])
        assert not np.intersect1d(ids[t].astype("U4"), ids[q].astype("U4")).size
        p = z["p"]
        base = z["base"]
    assert p.shape == (2, 2, len(q)) and np.isfinite(p).all()
    w = 2048 / (len(t) + 2048)
    linear = expit((1 - w) * odds(base) + w * odds(p[:, 0]))
    # Express the second arm's change versus each of its own linear comparators on the shared global baseline.
    nonlinear = expit(odds(base) + odds(p[:, 1]) - odds(linear))
    return np.stack([base, base]), np.stack([p[:, 1], nonlinear])


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "report":
        assess(OUT, REPORT, read, METHODS, "rank_first_comb_local_weight")
    else:
        import torch
        from experiments.lightpfn_d02.run import load_manifest

        raw, y, g, ids = load_manifest()
        x = raw.copy()
        for col in editable.CATEGORIES:
            x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
        factory = editable.release()
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        with threadpool_limits(1):
            for tag in sys.argv[1:]:
                run(tag, raw, x, y, g, ids, factory)
