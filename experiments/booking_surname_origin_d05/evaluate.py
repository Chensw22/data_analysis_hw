"""Measure the value of observing a graph-supported origin on naturally missing records."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
from scipy.special import expit
from experiments.booking_surname_origin_d05.graph import OUT, REPORT, graph
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity


def read(tag, ids, y, t, q, data):
    roster, g, _, component, _, obs, home, sham = data
    np.testing.assert_array_equal(ids, roster)
    before = []
    after = []
    raw = []
    for family in ("tree", "context"):
        with np.load(OUT / f"{tag}_{family}.npz") as z:
            s = z["s"]
            for k, val in (
                ("t", t),
                ("q", q),
                ("ids", ids[q]),
                ("support", ids[s]),
                ("labels", y[s]),
                ("joint_labels", 3 * y[s].astype(int) + home[s]),
                ("origin", home[q]),
                ("observed", obs[q]),
                ("null", sham[q]),
            ):
                np.testing.assert_array_equal(z[k], val)
            assert (
                np.isin(s, t).all()
                and (home[s] >= 0).all()
                and z["protocol"].item() == sha256(REPORT / "protocol.json")
            )
            direct = z["direct"]
            joint = z["joint"].reshape(len(q), 2, 3)
        np.testing.assert_allclose(joint.sum((1, 2)), 1, atol=1e-6)
        weights = joint.sum(1)
        marg = (direct * weights).sum(1)
        unseen = joint[:, 1].sum(1)
        assert (weights > 0).all()
        cond = joint[:, 1] / weights
        base = np.stack([marg, unseen])
        before.append(odds(base))
        arms = []
        for values in (home[q], sham[q]):
            v = values.clip(0)
            pair = np.stack([direct[np.arange(len(q)), v], cond[np.arange(len(q)), v]])
            change = odds(pair) - odds(base)
            change[:, values < 0] = 0
            arms.append(shared_delta(*change))
        after.append(arms)
        raw.append((base, direct, cond))
    prior = np.mean(before, axis=(0, 1))
    delta = np.stack(after)
    return expit(prior), expit(prior + np.concatenate([shared_delta(*delta)[None], delta])), raw


def main():
    ids, y, parent, known, late = load_booking_conformity()
    data = graph()
    _, g, _, cc, _, obs, home, _ = data
    active = (obs < 0) & (home >= 0)
    observed = obs >= 0
    bookings = pd.Series(g[observed]).groupby(cc[observed]).nunique()
    independent = pd.Series(cc).map(bookings).fillna(0).to_numpy() > 1
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        ix = q[active[q]]
        a, b, _ = read(f"fold{k}", ids, y, t, q, data)
        base[q] = a
        native[:, :, q] = b
        held[:, :, q] = parent[q]
        held[:, :, ix] = replay(parent[ix], a[active[q]], b[:, :, active[q]], 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    mask = known & active[: len(y)]
    for label, m in (("overall", known), ("later", late), ("eligible", mask)):
        use = m & mask
        report[label] = {
            method: {
                arm: dict(
                    native=comparison(y[use], base[use], native[i, j, use]),
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, method in enumerate(("shared", "tree", "context"))
        }
    audit = known & observed[: len(y)] & independent[: len(y)]
    report["counterfactual_known_home"] = comparison(y[audit], base[audit], native[0, 0, audit])
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    quality = report["eligible"]["shared"]["real"]["native"]
    report["full_fit"] = bool(
        a > max(0, b)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and (quality["net"] > 0 or quality["after_log_loss"] < quality["before_log_loss"])
    )
    if report["full_fit"] and all((OUT / f"full_{fam}.npz").exists() for fam in ("context", "tree")):
        q = np.arange(len(y), len(ids))
        lo, hi, _ = read("full", ids, y, np.arange(len(y)), q, data)
        p = parent[q]
        a = p.copy()
        b = a.copy()
        a[active[q]], b[active[q]] = lo[active[q]], hi[0, 0, active[q]]
        pred = replay(p, a, b, 0.25, 1e-7)
        report["changed"] = int(((pred >= 0.5) != (p >= 0.5)).sum())
        freeze(ids[q], p, a, b, pred, report, version="rank_first_graph_origin_disclosure", weight=0.25)
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        report["overall"]["shared"]["real"]["transfer"]["net"],
        report["overall"]["shared"]["shuffled"]["transfer"]["net"],
        quality,
        report["full_fit"],
        flush=True,
    )


if __name__ == "__main__":
    main()
