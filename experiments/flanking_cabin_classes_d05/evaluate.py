"""Replay observed training-cabin outcomes on unseen bookings."""

from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from scipy.special import expit
from experiments.causilo_full_control_d03.run import comparison
from experiments.causilo_regional_background_d04.run import freeze
from experiments.receipt_heterogeneity_d05.evaluate import odds, shared_delta
from experiments.tabicl_cluster_context_d02.freeze_rebased_increment import replay
from kaggle_workflow import sha256
from scored_context_incumbent import ART, load_booking_conformity

OUT = ART / "flanking_cabin_classes_d05"
REPORT = ROOT / "reports" / OUT.name


def read(tag, ids, y, t, q):
    source = ART / "tabicl_cluster_context_d02" / f"{tag}_ordinary.npz"
    with (
        np.load(OUT / f"{tag}.npz") as z,
        np.load(source) as ctx,
        np.load(ART / "tabicl_four_view_d03" / source.name) as ref,
    ):
        s = z["s"]
        for a, b in (
            (s, ctx["support"]),
            (t, z["t"]),
            (q, z["q"]),
            (q, ref["query"]),
            (ids[q], z["ids"]),
            (ids[s], z["context"]),
            (y[s], z["labels"]),
        ):
            np.testing.assert_array_equal(a, b)
        assert ref["source_hash"].item() == sha256(source)
        assert np.isin(s, t).all()
        donors, lookup = z["donors"], z["lookup"]
        live = donors[:, 0] >= 0
        np.testing.assert_array_equal(live, donors[:, 1] >= 0)
        np.testing.assert_array_equal(lookup == 3, np.broadcast_to(~live, lookup.shape))
        assert np.isin(donors[live], t).all()
        groups = ids.astype("U4")
        assert (groups[donors[live]] != groups[np.r_[s, q][live], None]).all()
        np.testing.assert_array_equal(lookup[0, live], y[donors[live]].sum(1))
        cnt = lookup[:, len(s) :]
        raw = z["joint"].reshape(2, len(q), 2, 4)
        orig, direct, size = ref["p"], z["direct"], z["size"]
    np.testing.assert_allclose(raw.sum((2, 3)), 1, atol=1e-6)
    assert np.isfinite(direct).all() and ((direct >= 0) & (direct <= 1)).all()
    select = np.take_along_axis(raw, cnt[:, :, None, None], axis=3)[..., 0]
    denom = select.sum(2)
    valid = live[len(s) :] & (denom > 0).all(0)
    marginal = raw[:, :, 1].sum(2)
    cond = np.divide(select[:, :, 1], denom, out=marginal.copy(), where=denom > 0)
    moves = np.stack([odds(direct) - odds(orig), odds(cond) - odds(marginal)])
    moves[:, :, ~valid] = 0
    delta = shared_delta(*moves)
    native = expit(odds(orig) + np.concatenate([delta[None], moves], axis=0))
    return orig, native, valid, size, (direct, marginal, cond)


def main():
    ids, y, parent, known, late = load_booking_conformity()
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    base = np.full(len(y), np.nan)
    native, held = (np.full((3, 2, len(y)), np.nan) for _ in range(2))
    active = np.zeros(len(y), bool)
    size = np.zeros(len(y), int)
    report = dict(reference=59376537, protocol=sha256(REPORT / "protocol.json"), folds={})
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        a, b, active[q], size[q], _ = read(f"fold{k}", ids, y, t, q)
        base[q], native[:, :, q] = a, b
        held[:, :, q] = replay(parent[q], a, b, 0.25, 1e-7)
        report["folds"][str(k)] = comparison(y[q], parent[q], held[0, 0, q])
    np.testing.assert_array_equal(np.isfinite(held), np.broadcast_to(known, held.shape))
    for part, mask in (
        ("overall", known),
        ("later", late),
        ("eligible", active),
        ("unavailable", known & ~active),
        ("solo", known & (size == 1)),
        ("group", known & (size > 1)),
    ):
        report[part] = {
            name: {
                arm: dict(
                    native=comparison(y[mask], base[mask], native[i, j, mask]),
                    transfer=comparison(y[mask], parent[: len(y)][mask], held[i, j, mask]),
                )
                for j, arm in enumerate(("real", "permuted"))
            }
            for i, name in enumerate(("shared", "direct", "conditional"))
        }
    real, null = [a["transfer"]["net"] for a in report["overall"]["shared"].values()]
    report["full_fit"] = real > max(0, null) and report["later"]["shared"]["real"]["transfer"]["net"] >= 0
    if report["full_fit"] and (OUT / "full.npz").exists():
        q = np.arange(len(y), len(ids))
        a, b, valid, _, _ = read("full", ids, y, np.arange(len(y)), q)
        pred = replay(parent[q], a, b[0, 0], 0.25, 1e-7)
        report.update(
            eligible_test=int(valid.sum()), test_changes=int(((pred >= 0.5) != (parent[q] >= 0.5)).sum())
        )
        freeze(
            ids[q],
            parent[q],
            a,
            b[0, 0],
            pred,
            report,
            version="rank_first_flanking_cabin_counts",
            weight=0.25,
        )
    (REPORT / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(real, null, report["full_fit"], flush=True)


if __name__ == "__main__":
    main()
