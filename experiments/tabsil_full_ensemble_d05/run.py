"""Fit all eight TabSil ensemble members serially at two context capacities."""

from pathlib import Path
import gc
import json
import sys
import time
import resource

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.receipt_index_directions_d05.run import get_rows, odds
from experiments.replicated_exclusion_d05.run import states
from experiments.independent_booking_partition_d05.assess import assess
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

REPORT = ROOT / "reports/tabsil_full_ensemble_d05"
OUT = ART / REPORT.name
METHODS = ("eight",)


def exact_member(model, member, x, y, s, q):
    encoded = model._fit_labels(y[s])
    model.fit_members(x.iloc[s].reset_index(drop=True), encoded, [member])
    np.testing.assert_array_equal(model.classes_, [0, 1])
    np.testing.assert_array_equal(model.y_trains_[0], member.class_permutation[y[s]])
    assert model.contexts_[0][2].n_train == len(s)

    def predict(rows):
        pr = model.predict_proba(x.iloc[rows].reset_index(drop=True))
        assert pr.shape == (len(rows), 2) and np.isfinite(pr).all() and ((pr >= 0) & (pr <= 1)).all()
        np.testing.assert_allclose(pr.sum(1), 1, atol=2e-5)
        return pr[:, 1]

    p = np.concatenate([predict(q[i : i + 512]) for i in range(0, len(q), 512)])
    v = np.linspace(0, len(q) - 1, 13, dtype=int)
    err = float(np.max(abs(p[v] - predict(q[v]))))
    assert err < 2e-4, err
    model.contexts_ = None
    gc.collect()
    return p, err


def verify(model, x, y, ids):
    s = np.linspace(0, len(y) - 1, 150, dtype=int)
    q = np.arange(len(y), len(y) + 32)
    model.n_estimators = 8
    model.fit(x.iloc[s].reset_index(drop=True), y[s])
    original = model.predict_proba(x.iloc[q].reset_index(drop=True))[:, 1]
    model.contexts_ = None
    members = model._default_members(np.random.default_rng(441), 2)
    result = np.stack([exact_member(model, m, x, y, s, q)[0] for m in members])
    diff = float(np.max(abs(result.mean(0) - original)))
    np.testing.assert_allclose(result.mean(0), original, atol=2e-5, rtol=0)
    assert len(members) == len({m.seed for m in members}) == 8
    record = dict(
        ensemble_error=diff,
        members=len(members),
        train_rows=len(s),
        query_rows=len(q),
        protocol=sha256(REPORT / "protocol.json"),
    )
    (REPORT / "verification.json").write_text(json.dumps(record, indent=2) + "\n")
    return members


def worker(tags):
    import torch
    from experiments.lightpfn_d02.run import load_manifest

    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    x, y, _, ids = load_manifest()
    for col in author.CATEGORIES:
        x[col] = pd.Categorical(x[col])
    spec = json.loads(author.PROTOCOL.read_text())["sources"]["tabsil"]
    model = author.make("tabsil", OUT, spec)
    model.n_estimators = 8
    # Above this number of cells the author implementation streams the column/row stages.
    model.model.inference_chunk_cells = 32768
    members = model._default_members(np.random.default_rng(441), 2)
    for tag in tags:
        if tag == "verify":
            verify(model, x, y, ids)
            continue
        t, q, small = author.rows("tabsil", tag, ids, y)
        path = OUT / f"{tag}.npz"
        if path.exists():
            read(tag, ids, y, t, q)
            continue
        runs = []
        hashes = []
        for capacity, s in (("small", small), ("full", t)):
            forecasts = []
            for index, m in enumerate(members):
                dest = OUT / f"{tag}_{capacity}_{index}.npz"
                if not dest.is_file():
                    start = time.monotonic()
                    p, e = exact_member(model, m, x, y, s, q)
                    if capacity == "small" and index == 0 and (author.OUT / f"tabsil_{tag}.npz").exists():
                        np.testing.assert_allclose(p, author.load("tabsil", tag, ids, y), atol=3e-5, rtol=0)
                    tmp = dest.with_suffix(".tmp.npz")
                    np.savez_compressed(
                        tmp,
                        s=s,
                        q=q,
                        ids=ids[q],
                        labels=y[s],
                        p=p,
                        error=e,
                        seed=m.seed,
                        permutation=m.class_permutation,
                        kind=m.kind,
                        protocol=sha256(REPORT / "protocol.json"),
                        seconds=time.monotonic() - start,
                        rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                    )
                    tmp.replace(dest)
                    print(tag, capacity, index, round(time.monotonic() - start), flush=True)
                with np.load(dest) as z:
                    for k, v in (
                        ("s", s),
                        ("ids", ids[q]),
                        ("labels", y[s]),
                        ("seed", m.seed),
                        ("permutation", m.class_permutation),
                        ("kind", m.kind),
                        ("protocol", sha256(REPORT / "protocol.json")),
                    ):
                        np.testing.assert_array_equal(z[k], v)
                    assert z["error"] < 2e-4
                    forecasts.append(z["p"])
                hashes.append(sha256(dest))
            # The package averages probabilities in FP32 after restoring each class permutation.
            runs.append(np.stack(forecasts).mean(0, dtype=np.float32))
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            s=small,
            ids=ids[q],
            labels=y[t],
            pairs=runs,
            member_hashes=hashes,
            protocol=sha256(REPORT / "protocol.json"),
        )
        tmp.replace(path)


def read(tag, ids, y, t, q):
    tr, qu, s = author.rows("tabsil", tag, ids, y)
    np.testing.assert_array_equal(t, tr)
    np.testing.assert_array_equal(q, qu)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("s", s),
            ("labels", y[t]),
            ("ids", ids[q]),
            ("protocol", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[k], v)
        files = [OUT / f"{tag}_{size}_{k}.npz" for size in ("small", "full") for k in range(8)]
        np.testing.assert_array_equal(z["member_hashes"], [sha256(f) for f in files])
        b, p = z["pairs"].astype(float)
    st = states(ids)[q]
    cells = pd.DataFrame(dict(state=st, tier=np.digitize(b, np.quantile(b, np.arange(1, 10) / 10))))
    perm = np.arange(len(q))
    rng = np.random.default_rng(4715)
    for ix in cells.groupby(list(cells), sort=True).indices.values():
        perm[ix] = rng.permutation(ix)
    return b[None], np.stack([p, expit(odds(b) + (odds(p) - odds(b))[perm])])[None]


def report():
    r = assess(OUT, REPORT, read, METHODS, "rank_first_tabsil_full_ensemble")
    if "repartitioned" in r:
        ids, y, champ, _, _ = load_booking_conformity()
        by = {}
        for i in range(5):
            tag = "alt" + str(i)
            t, q = get_rows(tag)
            b, p = read(tag, ids, y, t, q)
            for n, a in author.references(tag, ids, y, champ).items():
                if n not in by:
                    by[n] = np.full((3, len(y)), np.nan)
                by[n][:, q] = np.vstack([a, replay(a, b[0], p[0], 0.25, 1e-7)])
        r["reference_sensitivity"] = {n: [comparison(y, a[0], p) for p in a[1:]] for n, a in by.items()}
        (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")
    return r


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "report":
        report()
    else:
        worker(sys.argv[1:])
