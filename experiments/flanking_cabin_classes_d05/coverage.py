"""Check observed native predictions on the inherited unanimous-error panel."""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from experiments.companion_authenticity_d05.evaluate import read as companions
from experiments.companion_residual_classes_d05.evaluate import read as subclasses
from experiments.companion_residual_classes_d05.messages import forecast as messages
from experiments.flanking_cabin_classes_d05.evaluate import read as flanking, REPORT
from experiments.joint_receipt_diffusion_d05.coverage import remaining as prior
from experiments.receipt_ratio_normalization_d05.evaluate import read as row_norm
from experiments.receipt_ratio_normalization_d05.evaluate_both import forecast as doubly_norm
from scored_context_incumbent import ART, load_booking_conformity


def remaining():
    prev, held, vote, eligible = prior()
    ids, y, parent, known, _ = load_booking_conformity()
    rows = np.flatnonzero(known)
    np.testing.assert_array_equal(held, ids[rows])
    with np.load(ART / "dec02_three_action_repair_policy/design.npz") as z:
        f, r = z["folds"][0, : len(y)], z["reserved"][: len(y)]
    bank = {}
    family = {}
    for k in range(5):
        t, q = np.flatnonzero(~r & (f != k)), np.flatnonzero(known & (f == k))
        tag = f"fold{k}"

        def add(name, indices, values):
            p = np.asarray(values)
            assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
            dest = bank.setdefault(name, np.full(len(held), np.nan))
            idx = np.searchsorted(rows, indices)
            np.testing.assert_array_equal(rows[idx], indices)
            assert np.isnan(dest[idx]).all()
            dest[idx] = p

        def arms(name, idx, values, primary=None):
            for arm, v in zip(("real", "permuted"), values, strict=True):
                key = name + "_" + arm
                add(key, idx, v)
                if arm == "real" and primary:
                    family[key] = primary

        ix, a, b, c, d, _, m, h, _ = companions(tag, ids, y, t, q)
        add("peer_independent", ix, a)
        add("peer_joint", ix, d)
        for key, p in (("shared", b), ("density", c), ("marginal", m), ("observed", h)):
            arms("peer_" + key, ix, p, "peer" if key == "shared" else None)
        with np.load(ART / "companion_authenticity_d05" / f"{tag}.npz") as z:
            for key, p in zip(("individual", "companion", "together"), z["views"], strict=True):
                add("peer_" + key, ix, p)
        a, b, _ = subclasses(tag, ids, y, t, q)
        for i, key in enumerate(("conditioned", "marginal")):
            add("subclass_" + key + "_baseline", q, a[i])
            arms("subclass_" + key, q, b[i], "subclass" if i == 0 else None)
        _, b, live = messages(tag, ids, y, t, q, parent)
        for i, key in enumerate(("reference", "native")):
            arms("message_" + key, q[live], b[i][:, live], "subclass" if i == 0 else None)
        _, b, _ = row_norm(tag, ids, y, t, q)
        for key, p in zip(("half_a", "half_b", "pooled"), b, strict=True):
            arms("receipt_" + key, q, p, "receipt" if key == "pooled" else None)
        _, _, b, _ = doubly_norm(tag, ids, y, t, q)
        arms("receipt_two_margins", q, b, "receipt")
        _, b, live, _, raw = flanking(tag, ids, y, t, q)
        for key, p in zip(("shared", "direct", "conditional_move"), b, strict=True):
            arms("flanking_" + key, q[live], p[:, live], "cabin" if key == "shared" else None)
        for key, p in zip(("binary", "marginal", "conditioned"), raw, strict=True):
            arms("flanking_" + key, q, p)
        with np.load(ART / "neighbor_outcome_association_d05" / f"{tag}.npz") as z:
            np.testing.assert_array_equal(z["ids"], ids[q])
            v = z["after"]
            live = z["donors"][:, 0] >= 0
            for j, key in enumerate(("shared", "a", "b")):
                arms("association_" + key, q[live], v[:, j][:, live], "association" if j == 0 else None)
    wrong = y[rows] != vote
    masks = {k: np.isfinite(v) & ((v >= 0.5) != vote) for k, v in bank.items()}
    families = {
        k: np.logical_or.reduce([masks[h] for h, v in family.items() if v == k])
        for k in sorted(set(family.values()))
    }
    union = np.logical_or.reduce(list(masks.values()))
    n_family = np.sum(list(families.values()), axis=0)

    def counts(selector):
        return dict(
            fixed=int((eligible & wrong & selector).sum()), harmed=int((eligible & ~wrong & selector).sum())
        )

    _, inv, n = np.unique(ids.astype("U4"), return_inverse=True, return_counts=True)
    sz = n[inv[rows]]
    report = dict(
        prior_errors=prev["remaining"],
        prior_correct=int((eligible & ~wrong).sum()),
        any_native=counts(union),
        primary=counts(n_family >= 1),
        two_primary_families=counts(n_family >= 2),
        remaining=int((eligible & wrong & ~union).sum()),
        booking_size={
            key: dict(
                prior=int((eligible & wrong & m).sum()), remaining=int((eligible & wrong & m & ~union).sum())
            )
            for key, m in (("solo", sz == 1), ("pair", sz == 2), ("larger", sz > 2))
        },
        families={k: counts(v) for k, v in families.items()},
        heads={k: dict(covered=int(np.isfinite(bank[k]).sum()), **counts(mask)) for k, mask in masks.items()},
    )
    assert report["remaining"] + report["any_native"]["fixed"] == report["prior_errors"]
    return report, held, vote, eligible & ~union


if __name__ == "__main__":
    report, *_ = remaining()
    (REPORT / "coverage.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report["any_native"], report["remaining"], flush=True)
