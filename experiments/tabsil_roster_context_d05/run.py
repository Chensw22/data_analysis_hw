"""Supply a TabSil learner with aligned, label-free booking and cabin composition."""

from pathlib import Path
import sys
import json
import gc

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from experiments.author_ensemble_forecasts_d05 import run as author
from experiments.independent_booking_partition_d05.assess import assess
from experiments.receipt_index_directions_d05.run import get_rows, FEES
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from experiments.causilo_full_control_d03.run import comparison
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "tabsil_roster_context_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("roster",)


def roster(ids, g):
    from iterate import build_features
    from joint_party_tabicl_n26 import features

    raw = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{p}.csv", usecols=lambda c: c != "Transported")
            for p in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(raw.PassengerId, ids)
    tree, _ = build_features(raw, True)
    peer, size = features(raw, g)
    cols = [
        "SurnameCount",
        "CabinOccupants",
        "PeerCryoSleepRate",
        "PeerKnownCryoCount",
        "PeerMeanAge",
        "GroupChildren",
    ]
    extra = pd.concat([tree[cols], peer[["other_" + name for name in FEES]]], axis=1)
    assert extra.shape == (len(ids), 11) and extra.columns.is_unique
    np.testing.assert_allclose(extra.PeerMeanAge, peer.other_age, equal_nan=True)
    assert np.isnan(extra.loc[size == 1, ["other_" + name for name in FEES]].to_numpy()).all()
    return extra.to_numpy(float), extra.columns.tolist(), size


def donors(rows, state, size, rng):
    cell = pd.DataFrame(dict(state=state[rows], size=size[rows]))
    out = rows.copy()
    for ix in cell.groupby(list(cell), sort=True).indices.values():
        if len(ix) > 1:
            sh = rng.permutation(ix)
            out[sh] = rows[np.roll(sh, 1)]
    np.testing.assert_array_equal(np.sort(out), np.sort(rows))
    np.testing.assert_array_equal(state[out], state[rows])
    np.testing.assert_array_equal(size[out], size[rows])
    return out


def worker(tags):
    import torch
    from experiments.lightpfn_d02.run import load_manifest

    x, y, g, ids = load_manifest()
    ex, cols, size = roster(ids, g)
    state = author.states(ids)
    for col in author.CATEGORIES:
        x[col] = pd.Categorical(x[col])
    spec = json.loads(author.PROTOCOL.read_text())["sources"]["tabsil"]
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for tag in tags:
        t, q, s = author.rows("tabsil", tag, ids, y)
        dest = OUT / f"{tag}.npz"
        if dest.exists():
            read(tag, ids, y, t, q)
            continue
        if not (author.OUT / f"tabsil_{tag}.npz").exists():
            # The author worker runs in a fresh process to keep PyTorch's interop thread configuration stable.
            import subprocess

            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "experiments/author_ensemble_forecasts_d05/run.py"),
                    "tabsil",
                    tag,
                ],
                check=True,
            )
        raw = author.load("tabsil", tag, ids, y)
        rng = np.random.default_rng(93277)
        rows = np.r_[s, q]
        mix = np.r_[donors(s, state, size, rng), donors(q, state, size, rng)]
        ps = []
        check = []
        for source in (rows, mix):
            xt = pd.concat(
                [x.iloc[rows].reset_index(drop=True), pd.DataFrame(ex[source], columns=cols)], axis=1
            )
            model = author.make("tabsil", OUT, spec)
            model.fit(xt.iloc[: len(s)], y[s])
            np.testing.assert_array_equal(model.classes_, [0, 1])

            def predict(m, ix):
                pr = m.predict_proba(xt.iloc[len(s) + ix])
                assert pr.shape == (len(ix), 2) and np.isfinite(pr).all()
                np.testing.assert_allclose(pr.sum(1), 1, atol=2e-5)
                return pr[:, 1]

            ask = np.arange(len(q))
            p = np.concatenate([predict(model, v) for v in np.array_split(ask, (len(ask) + 383) // 384)])
            spot = np.linspace(0, len(q) - 1, 23, dtype=int)
            err = float(np.max(np.abs(p[spot] - predict(model, spot))))
            assert err < 3e-5
            ps.append(p)
            check.append(err)
            del model
            gc.collect()
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            s=s,
            ids=ids[q],
            labels=y[t],
            support_labels=y[s],
            cols=cols,
            swap=mix,
            base=raw,
            p=ps,
            errors=check,
            protocol=sha256(REPORT / "protocol.json"),
            source=sha256(author.OUT / f"tabsil_{tag}.npz"),
        )
        tmp.replace(dest)
        print(tag, len(q), float(np.mean(rows != mix)), flush=True)


def read(tag, ids, y, t, q):
    tr, qu, s = author.rows("tabsil", tag, ids, y)
    np.testing.assert_array_equal(t, tr)
    np.testing.assert_array_equal(q, qu)
    with np.load(OUT / f"{tag}.npz") as z:
        for k, v in (
            ("t", t),
            ("q", q),
            ("s", s),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("support_labels", y[s]),
            ("source", sha256(author.OUT / f"tabsil_{tag}.npz")),
            ("protocol", sha256(REPORT / "protocol.json")),
            ("base", author.load("tabsil", tag, ids, y)),
        ):
            np.testing.assert_array_equal(z[k], v)
        np.testing.assert_array_equal(np.sort(z["swap"][: len(s)]), np.sort(s))
        np.testing.assert_array_equal(np.sort(z["swap"][len(s) :]), np.sort(q))
        assert (z["errors"] < 3e-5).all() and z["p"].shape == (2, len(q))
        return z["base"][None], z["p"][None]


def report():
    r = assess(OUT, REPORT, read, METHODS, "rank_first_tabsil_roster_context")
    ids, y, champ, known, _ = load_booking_conformity()
    _, g, counts = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    out = np.full((3, len(y)), np.nan)
    for k in range(5):
        tag = f"fold{k}"
        t, q = get_rows(tag)
        b, p = read(tag, ids, y, t, q)
        out[:, q] = np.vstack([champ[q], replay(champ[q], b[0], p[0], 0.25, 1e-7)])
    r["booking_sizes"] = {}
    for name, mask in (("solo", counts[g[: len(y)]] == 1), ("shared", counts[g[: len(y)]] > 1)):
        m = known & mask
        r["booking_sizes"][name] = [comparison(y[m], out[0, m], v[m]) for v in out[1:]]
    (REPORT / "results.json").write_text(json.dumps(r, indent=2) + "\n")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "report":
        report()
    else:
        worker(sys.argv[1:])
