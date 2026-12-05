"""Compare whole-set and independent receipt matching under known training anchor labels."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.budget_edge_density_d05.evaluate import roster
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "solo_bill_matching_d05"
REPORT = ROOT / "reports" / OUT.name


def single(tag, ids, y, t, q, eligible, replica=False):
    ix = q[eligible[q]]
    s = t[eligible[t]]
    suffix = "_replica" if replica else ""
    with np.load(OUT / f"{tag}{suffix}.npz") as z:
        for k, v in (("t", t), ("q", q), ("s", s), ("active", ix), ("ids", ids[ix]), ("labels", y[s])):
            np.testing.assert_array_equal(z[k], v)
        assert z["protocol"].item() == sha256(
            REPORT / ("replication_protocol.json" if replica else "protocol.json")
        )
        donors = z["donors"]
        np.testing.assert_array_equal(z["donor_labels"], y[donors])
        assert np.isin(donors, s).all() and np.isin(z["train_sets"], s).all()
        np.testing.assert_array_equal(np.diff(np.sort(donors.reshape(len(ix), 12), axis=1), axis=1) > 0, True)
        indep, exact = z["evidence"].swapaxes(0, 1)
        prior = odds(z["prior"])
        base = prior + indep.mean(1)
        delta = (exact - indep).swapaxes(0, 1)
        heads = expit(base + np.concatenate([shared_delta(*delta)[None], delta]))
        logs = z["logp"].mean(-1)
    return ix, expit(base), heads, logs, expit(prior + exact)


def integrated(tag, ids, y, t, q, eligible):
    ix = q[eligible[q]]
    s = t[eligible[t]]
    with np.load(OUT / f"{tag}_integrated.npz") as z:
        for k, v in (("t", t), ("q", q), ("s", s), ("active", ix), ("ids", ids[ix]), ("labels", y[s])):
            np.testing.assert_array_equal(z[k], v)
        assert z["source"].item() == sha256(OUT / f"{tag}.npz") and z["protocol"].item() == sha256(
            REPORT / "integrated_protocol.json"
        )
        donors = z["banks"]
        assert donors.shape == (len(ix), 2, 12) and np.isin(donors, s).all()
        assert (np.diff(np.sort(donors.reshape(len(ix), 24), axis=1), axis=1) > 0).all()
        np.testing.assert_array_equal(z["donor_labels"], y[donors])
        indep, exact = z["evidence"].swapaxes(0, 1)
        assert indep.shape == exact.shape == (2, 2, 2, len(ix))
        prior = odds(z["prior"])
        base = prior + indep.mean((1, 2))
        difference = exact - indep
        geometric, mixture = shared_delta(difference[:, 0], difference[:, 1]).swapaxes(0, 1)
        heads = expit(base + np.stack([shared_delta(geometric, mixture), geometric, mixture]))
        logs = z["logp"]
    return ix, expit(base), heads, logs, expit(prior + exact)


def read(tag, ids, y, t, q, eligible, kind="original"):
    if kind == "integrated":
        return integrated(tag, ids, y, t, q, eligible)
    first = single(tag, ids, y, t, q, eligible)
    if kind == "original":
        return first
    second = single(tag, ids, y, t, q, eligible, True)
    ix, a, b, l, h = first
    xx, c, d, m, j = second
    np.testing.assert_array_equal(ix, xx)
    with np.load(OUT / f"{tag}.npz") as u, np.load(OUT / f"{tag}_replica.npz") as v:
        old = u["donors"].reshape(len(ix), 12)
        new = v["donors"].reshape(len(ix), 12)
        assert not (old[:, :, None] == new[:, None, :]).any()
    if kind == "replica":
        return second
    prior = (odds(a) + odds(c)) / 2
    f, g = odds(b) - odds(a), odds(d) - odds(c)
    delta = shared_delta(f, g) if kind == "agreement" else (f + g) / 2
    return ix, expit(prior), expit(prior + delta), (l + m) / 2, expit((odds(h) + odds(j)) / 2)


def main(kind):
    ids, y, parent, known, late = load_booking_conformity()
    _, g, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    elig = (n[g] == 1) & roster(ids)[2]
    active = known & elig[: len(y)]
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full((2, len(y)), np.nan)
    mass = np.full((2, 2, len(y)), np.nan)
    held, native = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    protocols = {"original": "protocol.json", "integrated": "integrated_protocol.json"}
    full_files = {"original": "full.npz", "integrated": "full_integrated.npz"}
    methods = ("shared", "geometric", "mixture") if kind == "integrated" else ("shared", "bank_a", "bank_b")
    report = dict(
        reference=59376537,
        protocol=sha256(REPORT / protocols.get(kind, "replication_protocol.json")),
        folds={},
    )
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix, a, b, logp, _ = read(f"fold{k}", ids, y, t, q, elig, kind)
        old[:, ix] = a
        native[:, :, ix] = b
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], a, b, 0.25, 1e-7)
        mass[:, :, ix] = logp[:, :, y[ix].astype(int), np.arange(len(ix))]
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    for name, m in (("overall", known), ("later", late), ("eligible", active)):
        v = m & active
        report[name] = {
            method: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[v], old[j, v], native[i, j, v]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(methods)
        }
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    losses = -mass[:, :, active].mean(2)
    report["identity_log_loss"] = dict(
        independent=losses[:, 0].tolist(), exact=losses[:, 1].tolist(), uniform=float(np.log(4))
    )
    gain, control = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    report["full_fit"] = bool(
        gain > max(0, control)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and losses[0, 1] < losses[1, 1]
    )
    if report["full_fit"] and (OUT / full_files.get(kind, "full_replica.npz")).is_file():
        q = np.arange(len(y), len(ids))
        ix, a, b, *_ = read("full", ids, y, np.arange(len(y)), q, elig, kind)
        p = parent[q]
        old = p.copy()
        new = p.copy()
        old[ix - len(y)], new[ix - len(y)] = a[0], b[0, 0]
        pred = replay(p, old, new, 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (p >= 0.5)).sum())
        freeze(
            ids[q],
            p,
            old,
            new,
            pred,
            report,
            version="rank_first_solo_receipt_matching" + ("" if kind == "original" else "_" + kind),
            weight=0.25,
        )
    (REPORT / ("results.json" if kind == "original" else kind + "_results.json")).write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(
        kind, gain, control, report["later"]["shared"]["real"]["transfer"]["net"], losses, report["full_fit"]
    )


if __name__ == "__main__":
    for kind in sys.argv[1:] or ["original"]:
        main(kind)
