"""Calibrate when to replace a TabICL vote with a TabSil vote in an independently fitted proxy."""

from pathlib import Path
import sys
import subprocess

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.optimize import minimize
from experiments.tabsil_attention_reliability_d05 import run as attention
from experiments.receipt_index_directions_d05.run import FEES, odds
from experiments.independent_booking_partition_d05.assess import assess
from kaggle_workflow import sha256
from scored_context_incumbent import ART

OUT = ART / "matched_family_reliability_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("conditional",)


def learn(features, eta, delta, target):
    def value(theta):
        gate = expit(features @ theta)
        mu = eta + gate * delta
        loss = np.sum(np.logaddexp(0, mu) - target * mu) + 4 * theta @ theta
        grad = features.T @ ((expit(mu) - target) * delta * gate * (1 - gate)) + 8 * theta
        return loss, grad

    opt = minimize(
        value, np.zeros(features.shape[1]), method="L-BFGS-B", jac=True, options={"ftol": 1e-13, "gtol": 1e-7}
    )
    assert opt.success, opt.message
    return opt.x


def calibrate(z, eta, delta, y, idx, end):
    mean = z[idx].mean(0)
    scale = z[idx].std(0).clip(0.04)
    feat = (z - mean) / scale
    feat = np.c_[np.ones(len(z)), feat]
    pp = eta[idx]
    cells = pd.DataFrame(
        dict(bin=np.digitize(pp, np.quantile(pp, np.arange(1, 10) / 10)), direction=delta[idx] > 0)
    )
    perm = np.arange(len(idx))
    rng = np.random.default_rng(88625)
    for v in cells.groupby(list(cells), sort=True).indices.values():
        perm[v] = rng.permutation(v)
    results = []
    coefs = []
    for train, test in ((feat[idx, :1], feat[end, :1]), (feat[idx], feat[end]), (feat[idx[perm]], feat[end])):
        coef = learn(train, pp, delta[idx], y[idx])
        results.append(expit(eta[end] + expit(test @ coef) * delta[end]))
        coefs.append(np.pad(coef, (0, feat.shape[1] - len(coef))))
    return results, coefs


def worker(tags):
    import torch
    from experiments.lightpfn_d02.run import load_manifest
    from experiments.catboost_single_missing_d03.run import fit
    from experiments.tabicl_row_representation_d03.run import estimator
    from experiments.native_graph_context_d05.run import causilo

    x, y, g, ids = load_manifest()
    cats = attention.author.CATEGORIES
    for col in cats:
        x[col] = x[col].astype(object).where(x[col].notna(), np.nan)
    tree_input = x.copy()
    for col in cats:
        tree_input[col] = tree_input[col].fillna("__MISSING__").astype(str)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for tag in tags:
        t, q, s, c, half = attention.plan(tag, ids, y)
        dest = OUT / f"{tag}.npz"
        source = attention.OUT / f"{tag}.npz"
        if not source.exists():
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "experiments/tabsil_attention_reliability_d05/run.py"),
                    tag,
                ],
                check=True,
            )
        if dest.exists():
            read(tag, ids, y, t, q)
            continue
        rows = np.r_[c, q]
        end = np.arange(len(c), len(rows))
        attention.read(tag, ids, y, t, q)
        with np.load(source) as z:
            sil = z["original"]
            support = z["features"][:, :, 0].mean(1)
            spread = z["heads"].std(1)
        model = estimator(1, False)
        model.fit(x.iloc[s], y[s])
        icl = np.concatenate(
            [model.predict_proba(x.iloc[v])[:, 1] for v in np.array_split(rows, (len(rows) + 511) // 512)]
        )
        del model
        if not tag.startswith("alt"):
            _, _, _, path = attention.author.design(tag, ids, y)
            with np.load(path) as z:
                np.testing.assert_allclose(icl[end], z["p"], atol=3e-5, rtol=0)
        causal = causilo(x, y, s, rows)
        tree = fit(tree_input, y, s).predict_proba(tree_input.iloc[rows])[:, 1]
        eta = odds(np.stack([icl, causal, tree])).mean(0)
        delta = (odds(sil) - odds(icl)) / 3
        feat = np.column_stack(
            [
                eta,
                abs(delta),
                abs(odds(causal) - odds(tree)),
                spread,
                support,
                (x.iloc[rows][FEES].fillna(0) > 0).any(axis=1),
                x.BookingSize.to_numpy()[rows] == 1,
                x.CryoSleep.astype(str).fillna("?").to_numpy()[rows] == "True",
            ]
        )
        assert np.isfinite(feat).all()
        fits = [calibrate(feat, eta, delta, y[c], np.flatnonzero(mask), end) for mask in (half, ~half)]
        tmp = dest.with_suffix(".tmp.npz")
        np.savez_compressed(
            tmp,
            t=t,
            q=q,
            s=s,
            c=c,
            half=half,
            ids=ids[q],
            labels=y[t],
            support_labels=y[s],
            calibration_labels=y[c],
            p=[a[0] for a in fits],
            coef=[a[1] for a in fits],
            native=[icl, causal, tree, sil],
            features=feat,
            source=sha256(source),
            protocol=sha256(REPORT / "protocol.json"),
        )
        tmp.replace(dest)
        print(tag, len(c), len(q), flush=True)


def read(tag, ids, y, t, q):
    tr, qu, s, c, half = attention.plan(tag, ids, y)
    np.testing.assert_array_equal(t, tr)
    np.testing.assert_array_equal(q, qu)
    with np.load(OUT / f"{tag}.npz") as z:
        for key, v in (
            ("q", q),
            ("s", s),
            ("t", t),
            ("c", c),
            ("half", half),
            ("ids", ids[q]),
            ("labels", y[t]),
            ("support_labels", y[s]),
            ("calibration_labels", y[c]),
            ("source", sha256(attention.OUT / f"{tag}.npz")),
            ("protocol", sha256(REPORT / "protocol.json")),
        ):
            np.testing.assert_array_equal(z[key], v)
        p = z["p"]
    assert p.shape == (2, 3, len(q)) and np.isfinite(p).all()
    v = expit(odds(p).mean(0))
    return v[:1], v[None, 1:]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    if sys.argv[1] == "report":
        assess(OUT, REPORT, read, METHODS, "rank_first_matched_family_reliability")
    else:
        worker(sys.argv[1:])
