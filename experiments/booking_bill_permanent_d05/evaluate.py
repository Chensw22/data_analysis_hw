"""Pass only the group-level outcome evidence from the observed receipt assignment."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit, logsumexp, gammaln
from experiments.booking_subset_energy_d05.design import by_size
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from scored_context_incumbent import ART, load_booking_conformity
from kaggle_workflow import sha256

OUT = ART / "booking_bill_permanent_d05"
REPORT = ROOT / "reports" / OUT.name
METHODS = ("shared", "permanent", "all_pairs")


def messages(law, states, h):
    potential = law + (h @ states.T)
    result = []
    for j in range(states.shape[1]):
        pos = states[:, j] == 1
        linked = logsumexp(potential[..., pos], axis=-1) - logsumexp(potential[..., ~pos], axis=-1) - h[:, j]
        neutral = logsumexp(law[..., pos], axis=-1) - logsumexp(law[..., ~pos], axis=-1)
        result.append(linked - neutral)
    return np.stack(result, axis=-1)


def check():
    rng = np.random.default_rng(672)
    s = (np.arange(32)[:, None] >> np.arange(5)) & 1
    unary = rng.normal(size=(9, 5))
    h = rng.normal(size=(9, 5))
    np.testing.assert_allclose(messages(unary @ s.T, s, h), 0.0, atol=2e-13)
    v = rng.normal(size=(9, 32))
    actual = messages(v, s, h)
    p = expit(h)
    b = np.exp(v)
    for j in range(5):
        keep = np.arange(5) != j
        context = np.prod(np.where(s[:, keep], p[:, None, keep], 1 - p[:, None, keep]), axis=-1)
        which = s[:, j] == 1
        expect = np.log((b * context)[:, which].sum(1) / (b * context)[:, ~which].sum(1)) - np.log(
            b[:, which].sum(1) / b[:, ~which].sum(1)
        )
        np.testing.assert_allclose(actual[:, j], expect, atol=1e-12)


def read(tag, ids, y, t, q, prior):
    adjusted = np.broadcast_to(prior, (3, 2, len(q))).copy()
    valid = np.zeros(len(q), bool)
    proper = []
    uniform = []
    with np.load(OUT / f"{tag}.npz") as z:
        for key, val in (("t", t), ("q", q), ("ids", ids[q]), ("labels", y[t])):
            np.testing.assert_array_equal(z[key], val)
        assert z["protocol"].item() == sha256(REPORT / "protocol.json")
        for n, rows in by_size(ids, q).items():
            np.testing.assert_array_equal(z[f"rows{n}"], rows)
            ix = np.searchsorted(q, rows)
            np.testing.assert_array_equal(q[ix], rows)
            valid[ix] = True
            s = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
            h = odds(prior[ix])
            law = z[f"law{n}"]
            assert law.shape == (2, 2, len(rows), len(s)) and np.isfinite(law).all() and (law < 1e-10).all()
            move = messages(law, s, h).swapaxes(0, 1)
            delta = np.concatenate([shared_delta(*move)[None], move])
            adjusted[:, :, ix] = expit(h + delta)
            if tag != "full":
                target = y[rows]
                mixed = (target.sum(1) > 0) & (target.sum(1) < n)
                actual = target.astype(int) @ (1 << np.arange(n))
                proper.extend(law[:, :, np.arange(len(rows)), actual][:, :, mixed].transpose(2, 0, 1))
                uniform.extend([gammaln(n + 1)] * mixed.sum())
    return adjusted, valid, proper, uniform


def main():
    check()
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    old = np.full(len(y), np.nan)
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    valid = np.zeros(len(y), bool)
    loss = []
    uniform = []
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        tag = f"fold{k}"
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        adj, mask, proper, un = read(tag, ids, y, t, q, parent[q])
        held[:, :, q] = replay(parent[q], parent[q], adj, 0.25, 1e-7)
        valid[q] = mask
        loss.extend(proper)
        uniform.extend(un)
        with np.load(ART / "tabicl_four_view_d03" / f"{tag}_ordinary.npz") as z:
            np.testing.assert_array_equal(z["query"], q)
            old[q] = z["p"]
        native[:, :, q], mask2, *_ = read(tag, ids, y, t, q, old[q])
        np.testing.assert_array_equal(mask, mask2)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    losses = -np.stack(loss).mean(0)
    report["mixed_bookings"] = len(loss)
    report["whole_assignment_log_loss"] = dict(
        uniform=float(np.mean(uniform)), true=losses[0, 0], shuffled=losses[1, 0]
    )
    report["pairwise_composite_loss"] = losses[:, 1].tolist()
    for name, m in (("overall", known), ("later", late), ("eligible", valid)):
        report[name] = {
            v: {
                arm: dict(
                    transfer=comparison(y[m], parent[: len(y)][m], held[i, j, m]),
                    native=comparison(y[m], old[m], native[i, j, m]),
                )
                for j, arm in enumerate(("real", "shuffled"))
            }
            for i, v in enumerate(METHODS)
        }
    a, b = [v["transfer"]["net"] for v in report["overall"]["shared"].values()]
    report["full_fit"] = bool(
        a > max(0, b)
        and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
        and losses[0, 0] < losses[1, 0]
    )
    if report["full_fit"] and (OUT / "full.npz").is_file():
        q = np.arange(len(y), len(ids))
        p = parent[q]
        adj, *_ = read("full", ids, y, np.arange(len(y)), q, p)
        result = replay(p, p, adj[0, 0], 0.25, 1e-7)
        report["changed"] = int(((result >= 0.5) != (p >= 0.5)).sum())
        freeze(
            ids[q], p, p, adj[0, 0], result, report, version="rank_first_booking_bill_permanent", weight=0.25
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        a,
        b,
        report["later"]["shared"]["real"]["transfer"]["net"],
        report["whole_assignment_log_loss"],
        report["full_fit"],
    )


if __name__ == "__main__":
    main()
