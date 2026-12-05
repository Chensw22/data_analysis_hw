"""Compare exact joint ownership posteriors with focal ownership and direct predictions."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, logsumexp
from experiments.booking_subset_energy_d05.design import by_size
from experiments.booking_bill_permanent_d05.evaluate import OUT, REPORT
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def read(tag, kind, ids, y, t, q):
    blocks = by_size(ids, q)
    ix = np.sort(np.concatenate([a.ravel() for a in blocks.values()]))
    data = OUT / f"{tag}_ownership.npz"
    with np.load(data) as z:
        for key, v in (("active", ix), ("ids", ids[ix]), ("q", q), ("t", t), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], v)
        assert z["source"].item() == sha256(OUT / f"{tag}.npz") and z["protocol"].item() == sha256(
            REPORT / "ownership_protocol.json"
        )
        blind, direct = z["direct"]
        own = np.empty((2, 2, len(ix)))
        all_bills = np.empty_like(own)
        for n, rows in blocks.items():
            pos = np.searchsorted(ix, rows)
            np.testing.assert_array_equal(ix[pos], rows)
            bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
            prior = odds(blind[pos]) @ bits.T
            for a in range(2):
                for fit in range(2):
                    joint = prior + z[f"whole{n}_{a}_{fit}"]
                    single = prior[:, :, None] + z[f"own{n}_{a}_{fit}"]
                    for j in range(n):
                        one = bits[:, j] == 1
                        own[a, fit, pos[:, j]] = logsumexp(single[:, one, j], axis=1) - logsumexp(
                            single[:, ~one, j], axis=1
                        )
                        all_bills[a, fit, pos[:, j]] = logsumexp(joint[:, one], axis=1) - logsumexp(
                            joint[:, ~one], axis=1
                        )
                    if n == 2:
                        np.testing.assert_allclose(own[a, fit, pos], all_bills[a, fit, pos], atol=2e-12)
    base = own if kind == "others" else np.broadcast_to(odds(direct), own.shape)
    diff = (all_bills - base).swapaxes(0, 1)
    mid = base.mean(1)
    delta = np.concatenate([shared_delta(*diff)[None], diff])
    return ix, expit(mid), expit(mid + delta), (blind, direct, expit(own), expit(all_bills))


def evaluate(kind):
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    old = np.full((2, len(y)), np.nan)
    blind, direct = (np.full(len(y), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(REPORT / "ownership_protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, extra = read(f"fold{k}", kind, ids, y, t, q)
        old[:, ix] = a
        native[:, :, ix] = b
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], a, b, 0.25, 1e-7)
        blind[ix], direct[ix] = extra[:2]
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    mask = np.isfinite(blind)
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    report["direct_ownership"] = comparison(y[mask], blind[mask], direct[mask])
    for name, m in (("overall", known), ("later", late), ("eligible", mask)):
        v = m & mask
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[v], old[j, v], native[i, j, v]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(("shared", "exact_fit", "pair_fit"))
        }
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    native_result = report["eligible"]["shared"]["real"]["native"]
    report["full_fit"] = bool(
        a > max(0, b)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and (native_result["net"] > 0 or native_result["after_log_loss"] < native_result["before_log_loss"])
    )
    if report["full_fit"] and (OUT / "full_ownership.npz").is_file():
        q = np.arange(len(y), len(ids))
        ix, old, b, *_ = read("full", kind, ids, y, np.arange(len(y)), q)
        p = parent[q]
        prior = p.copy()
        new = p.copy()
        prior[ix - len(y)], new[ix - len(y)] = old[0], b[0, 0]
        result = replay(p, prior, new, 0.25, 1e-7)
        report["changed"] = int(((result >= 0.5) != (p >= 0.5)).sum())
        freeze(
            ids[q], p, prior, new, result, report, version=f"rank_first_bill_ownership_{kind}", weight=0.25
        )
    (REPORT / f"{kind}_results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        kind,
        a,
        b,
        report["later"]["shared"]["real"]["transfer"]["net"],
        native_result["net"],
        report["full_fit"],
        flush=True,
    )


if __name__ == "__main__":
    for kind in ("others", "direct"):
        evaluate(kind)
