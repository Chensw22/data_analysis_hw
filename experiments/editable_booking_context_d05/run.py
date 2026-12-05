"""Specialize a frozen Comb representation by exactly partitioning the training cell statistics."""

from pathlib import Path
import json
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from experiments.new_foundation_models_d05.run import CATEGORIES
from experiments.receipt_index_directions_d05.run import get_rows, FEES
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART

REPORT = ROOT / "reports/editable_booking_context_d05"
OUT = ART / REPORT.name
RELEASE = ART / "comb_d05"
METHODS = ("fixed_cells",)


def release():
    spec = json.loads((REPORT / "protocol.json").read_text())
    wheel = RELEASE / spec["wheel"]
    for path, digest in (
        (wheel, spec["wheel_sha256"]),
        (RELEASE / "model.safetensors", spec["weight_sha256"]),
        (RELEASE / "config.json", spec["config_sha256"]),
    ):
        assert sha256(path) == digest
    with zipfile.ZipFile(wheel) as z:
        for n in z.namelist():
            if n.startswith("comb/") and n.endswith(".py"):
                assert (RELEASE / "package" / n).read_bytes() == z.read(n)
    sys.path.insert(0, str(RELEASE / "package"))
    from comb import CombClassifier
    from comb.checkpoint import weights_digest, SHA256

    assert weights_digest(RELEASE) == SHA256
    return CombClassifier


def probability(model, x, rows):
    pp = np.concatenate(
        [model.predict_proba(x.iloc[v]) for v in np.array_split(rows, (len(rows) + 511) // 512)]
    )
    assert pp.shape == (len(rows), 2) and np.isfinite(pp).all() and ((pp >= 0) & (pp <= 1)).all()
    np.testing.assert_allclose(pp.sum(1), 1, atol=2e-5)
    return pp[:, 1].astype(float)


def run(tag, x, y, g, ids, factory):
    t, q = get_rows(tag)
    assert not np.isin(g[t], g[q]).any()
    dest = OUT / f"{tag}.npz"
    if dest.exists():
        read(tag, ids, y, t, q)
        return
    model = factory(
        checkpoint=RELEASE,
        n_estimators=4,
        batch_size=1,
        device="cpu",
        use_amp=False,
        random_state=441,
        cell_m=1024,
    )
    model.fit(x.iloc[t], y[t])
    assert model.editable_ and model.n_rows_ == model.n_fit_rows_ == len(t) and model.cell_m_ == 1024
    np.testing.assert_array_equal(model.classes_, [0, 1])
    p = probability(model, x, q)
    paid = (x[FEES].fillna(0) > 0).any(axis=1).to_numpy()
    home = x.HomePlanet.astype(object).fillna("?").to_numpy()[t]
    cells = pd.DataFrame(dict(outcome=y[t], home=home))
    perm = np.arange(len(t))
    rng = np.random.default_rng(59119)
    for ix in cells.groupby(list(cells), sort=True).indices.values():
        perm[ix] = rng.permutation(ix)
    arms = []
    errors = []
    for regime in (paid[t], paid[t[perm]]):
        prediction = np.full(len(q), np.nan)
        combined = None
        for value in (False, True):
            s = t[regime == value]
            select = paid[q] == value
            shard = model.empty_like()
            shard.add(x.iloc[s], y[s])
            assert shard.n_rows_ == len(s) and shard.state_id_ == model.state_id_
            prediction[select] = probability(shard, x, q[select])
            if combined is None:
                combined = shard
            else:
                combined.merge(shard)
        assert combined.n_rows_ == len(t) and np.isfinite(prediction).all()
        max_total = 0.0
        for a, b in zip(model.batches_, combined.batches_, strict=True):
            np.testing.assert_array_equal(a.count.numpy(), b.count.numpy())
            d = float((a.total - b.total).abs().max())
            assert d < 1e-4, d
            max_total = max(max_total, d)
        spots = np.unique(np.linspace(0, len(q) - 1, 23, dtype=int))
        e = np.max(abs(probability(combined, x, q[spots]) - p[spots]))
        assert e < 3e-5, e
        arms.append(prediction)
        errors.append([max_total, e])
        del combined, shard
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        paid=paid[t],
        query_paid=paid[q],
        perm=perm,
        base=p,
        p=arms,
        errors=errors,
        protocol=sha256(REPORT / "protocol.json"),
    )
    tmp.replace(dest)
    print(tag, len(q), errors, flush=True)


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
            ("protocol", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[k], v)
        np.testing.assert_array_equal(np.sort(z["perm"]), np.arange(len(t)))
        np.testing.assert_array_equal(y[t], y[t[z["perm"]]])
        assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
        assert np.all(z["errors"] < np.array([1e-4, 3e-5])) and z["p"].shape == (2, len(q))
        return z["base"][None], z["p"][None]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "report":
        assess(OUT, REPORT, read, METHODS, "rank_first_editable_booking_context")
    else:
        import torch
        from experiments.lightpfn_d02.run import load_manifest

        x, y, g, ids = load_manifest()
        for col in CATEGORIES:
            x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
        factory = release()
        torch.set_num_threads(2)
        torch.set_num_interop_threads(1)
        with threadpool_limits(1):
            for tag in sys.argv[1:]:
                run(tag, x, y, g, ids, factory)
