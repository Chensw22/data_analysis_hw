"""Add booking-context trees and independently routed Causilo to the fresh outer-fold reference."""

from pathlib import Path
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits
from experiments.causilo_full_control_d03.run import comparison
from experiments.receipt_heterogeneity_d05.evaluate import odds
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256
from iterate import build_features, fit

OUT = ART / "independent_booking_partition_d05"
REPORT = ROOT / "reports" / OUT.name


def run(k, ids, y, x, features, ck_hash):
    from experiments.causilo_cluster_context_d02.run import distances

    src = OUT / f"fold{k}.npz"
    dest = OUT / f"fold{k}_context_reference.npz"
    with np.load(src) as z:
        t, q = z["t"], z["q"]
        np.testing.assert_array_equal(z["ids"], ids[q])
        np.testing.assert_array_equal(z["labels"], y[t])
    assert not np.isin(ids[t].astype("U4"), ids[q].astype("U4")).any()
    protocol = sha256(REPORT / "context_protocol.json")
    if dest.exists():
        with np.load(dest) as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            assert (
                z["source"].item() == sha256(src)
                and z["protocol"].item() == protocol
                and z["weights"].item() == ck_hash
            )
        return
    d, route = distances(x, t, q)
    supp = np.stack([np.sort(t[np.argsort(v, kind="stable")[:2048]]) for v in d.T])
    causal = np.full(len(q), np.nan)
    for c, s in enumerate(supp):
        use = route == c
        if not use.any():
            continue
        with tempfile.TemporaryDirectory() as td:
            plan = Path(td) / "plan.npz"
            result = Path(td) / "output.npz"
            np.savez_compressed(plan, train=s, query=q[use])
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(ROOT / "experiments/causilo_four_member_context_d02/predict_worker.py"),
                    str(plan),
                    str(result),
                    "cpu",
                ],
                check=True,
            )
            with np.load(result) as a:
                np.testing.assert_array_equal(a["train"], s)
                np.testing.assert_array_equal(a["query"], q[use])
                causal[use] = a["p"]
    tree, model = fit("v11_group_context", {True: features}, t, y[t], q, 441)
    del model
    assert np.isfinite(causal).all() and np.isfinite(tree).all()
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp,
        t=t,
        q=q,
        ids=ids[q],
        labels=y[t],
        route=route,
        support=supp,
        support_labels=y[supp],
        causal=causal,
        tree=tree,
        weights=ck_hash,
        source=sha256(src),
        protocol=protocol,
    )
    tmp.replace(dest)
    print("completed independent context reference", k, flush=True)


def report(ids, y, known):
    from experiments.booking_graph_variation_d05.run import read

    parents = np.full((6, len(y)), np.nan)
    transfers = np.full((3, 2, len(y)), np.nan)
    single_transfers = transfers.copy()
    for k in range(5):
        src = OUT / f"fold{k}.npz"
        with (
            np.load(src) as a,
            np.load(OUT / f"fold{k}_context_reference.npz") as b,
            np.load(OUT / f"fold{k}_readouts.npz") as c,
        ):
            t, q = a["t"], a["q"]
            np.testing.assert_array_equal(b["ids"], ids[q])
            np.testing.assert_array_equal(c["labels"], y[q])
            np.testing.assert_array_equal(b["support_labels"], y[b["support"]])
            assert np.isin(b["support"], t).all() and b["source"].item() == c["source"].item() == sha256(src)
            assert b["protocol"].item() == sha256(REPORT / "context_protocol.json")
            head = np.stack([a["regional"], a["tree"], b["causal"], b["tree"]])
            stronger = expit(odds(head).mean(0))
            parents[:, q] = np.vstack([head, c["parent"], stronger])
            pr = c["p"]
            moves = np.stack([odds(pr[1:3]) - odds(pr[0]), odds(pr[3:5]) - odds(pr[0])])
            lo, hi = read(f"alt{k}", ids, y, t, q)
            transfers[:2, :, q] = expit(odds(stronger) + 0.25 * moves)
            transfers[2][:, q] = replay(stronger, lo[0], hi[0], 0.25, 1e-7)
            single_transfers[:2, :, q] = expit(odds(head[2]) + 0.25 * moves)
            single_transfers[2][:, q] = replay(head[2], lo[0], hi[0], 0.25, 1e-7)
    assert np.isfinite(parents).all() and np.isfinite(transfers).all()
    result = dict(protocol=sha256(REPORT / "context_protocol.json"))
    for label, mask in (("all", np.ones(len(y), bool)), ("previously_evaluated", known)):
        result[label] = dict(
            parents={
                name: dict(
                    correct=int(((p[mask] >= 0.5) == y[mask]).sum()), loss=float(log_loss(y[mask], p[mask]))
                )
                for p, name in zip(
                    parents,
                    ("tabicl", "ordinary_tree", "causilo", "context_tree", "two_model", "four_model"),
                    strict=True,
                )
            },
            transfer={
                name: {
                    arm: comparison(y[mask], parents[-1, mask], v[mask])
                    for v, arm in zip(pair, ("real", "sham"), strict=True)
                }
                for name, pair in zip(("angular", "balanced", "graph_variation"), transfers, strict=True)
            },
        )
        result[label]["posthoc_causilo_only"] = {
            name: {
                arm: comparison(y[mask], parents[2, mask], v[mask])
                for v, arm in zip(pair, ("real", "sham"), strict=True)
            }
            for name, pair in zip(("angular", "balanced", "graph_variation"), single_transfers, strict=True)
        }
    result["sensitivity_note"] = (
        "Causilo alone was inspected after observing the individual scores; it uses the same labeled rows and is not an additional validation population."
    )
    (REPORT / "context_reference.json").write_text(json.dumps(result, indent=2) + "\n")
    print(result["all"]["parents"], flush=True)
    print({n: [h["net"] for h in v.values()] for n, v in result["all"]["transfer"].items()}, flush=True)


if __name__ == "__main__":
    ids, y, _, known, _ = load_booking_conformity()
    from experiments.lightpfn_d02.run import load_manifest

    x, labels, _, ids2 = load_manifest()
    np.testing.assert_array_equal(ids, ids2)
    np.testing.assert_array_equal(labels, y)
    manifest = pd.concat(
        [
            pd.read_csv(ROOT / f"data/official/{p}.csv", usecols=lambda c: c != "Transported")
            for p in ("train", "test")
        ],
        ignore_index=True,
    )
    np.testing.assert_array_equal(manifest.PassengerId, ids)
    features = build_features(manifest, True)
    ck_hash = sha256(ART / "causilo_d02/model.safetensors")
    assert ck_hash == "b378d856b0d4cf894426b5d2023db186c44b5e0d1b9261046ccb1f433bc99bf2"
    with threadpool_limits(2):
        for mode in sys.argv[1:]:
            if mode == "report":
                report(ids, y, known)
            else:
                run(int(mode), ids, y, x, features, ck_hash)
